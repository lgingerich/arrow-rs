// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Evaluation of [`PushdownExpr`] directly on encoded Parquet pages via
//! [`GenericColumnReader`] and [`FilterValueDecoder`].

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Decimal32Type, Decimal64Type, DurationMicrosecondType, DurationMillisecondType,
    DurationNanosecondType, DurationSecondType, Float16Type, Float32Type, Float64Type, Int8Type,
    Int16Type, Int32Type, Int64Type, Time32MillisecondType, Time32SecondType,
    Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, BooleanArray, Datum};
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder};
use arrow_schema::{DataType as ArrowType, TimeUnit};
use bytes::Bytes;
use half::f16;

use std::sync::Arc;

use crate::arrow::ProjectionMask;
use crate::arrow::array_reader::RowGroups;
use crate::arrow::arrow_reader::read_plan::FilterCollector;
use crate::arrow::arrow_reader::selection::{LoadedRowRanges, MaskCursor, RowSelectionStrategy};
use crate::arrow::arrow_reader::{
    ArrowPredicate, CompareOp, PushdownExpr, RowSelection, RowSelectionCursor,
};
use crate::arrow::record_reader::definition_levels::{
    DefinitionLevelBuffer, DefinitionLevelBufferDecoder,
};
use crate::arrow::schema::{ParquetField, parquet_to_arrow_field};
use crate::basic::{Encoding, PageType, Type as PhysicalType};
use crate::column::reader::GenericColumnReader;
use crate::column::reader::decoder::{ColumnValueDecoder, RepetitionLevelDecoderImpl};
use crate::encodings::rle::{MAX_RLE_DICTIONARY_BIT_WIDTH, RleDecoder, RleRun};
use crate::errors::{ParquetError, Result};
use crate::file::metadata::{ColumnChunkMetaData, RowGroupMetaData};
use crate::schema::types::{ColumnDescPtr, ColumnDescriptor, SchemaDescriptor};

/// Batch size used when scanning a row group without a prior [`RowSelection`].
const UNFILTERED_CHUNK_ROWS: usize = 8_192;

/// A [`PushdownExpr`] bound to a specific top-level leaf column.
#[derive(Debug, Clone)]
pub(crate) struct BoundPredicate {
    leaf_idx: usize,
    expr: BoundExpr,
}

/// Attempts to bind `predicate`'s [`PushdownExpr`] against `parquet_schema` and `row_groups`.
pub(crate) fn try_bind_predicate<'a>(
    predicate: &dyn ArrowPredicate,
    parquet_schema: &SchemaDescriptor,
    fields: Option<&ParquetField>,
    mut row_groups: impl Iterator<Item = &'a RowGroupMetaData>,
) -> Option<BoundPredicate> {
    let expr = predicate.pushdown_expr()?;
    let leaf_idx = single_leaf_column(predicate.projection(), parquet_schema)?;
    if !row_groups.all(|rg| is_all_dictionary_encoded(rg.column(leaf_idx))) {
        return None;
    }
    let col_desc = parquet_schema.column(leaf_idx);
    let arrow_type = fields
        .and_then(|f| f.top_level_leaf_arrow_type(leaf_idx).cloned())
        .or_else(|| {
            parquet_to_arrow_field(col_desc.as_ref())
                .ok()
                .map(|f| f.data_type().clone())
        })?;
    let expr = BoundExpr::bind(expr, col_desc.as_ref(), &arrow_type)?;
    Some(BoundPredicate { leaf_idx, expr })
}

/// Returns the single top-level, non-repeated leaf column index if `projection`
/// is eligible for encoded predicate pushdown.
pub(crate) fn single_leaf_column(
    projection: &ProjectionMask,
    parquet_schema: &SchemaDescriptor,
) -> Option<usize> {
    let mut leaves = (0..parquet_schema.num_columns()).filter(|idx| projection.leaf_included(*idx));
    let leaf_idx = leaves.next()?;
    if leaves.next().is_some() {
        return None;
    }
    let col = parquet_schema.column(leaf_idx);
    (col.path().parts().len() == 1 && col.max_rep_level() == 0).then_some(leaf_idx)
}

/// Returns `true` if every data page in `col_meta` is guaranteed to be
/// dictionary-encoded (`RLE_DICTIONARY` or `PLAIN_DICTIONARY`).
fn is_all_dictionary_encoded(col_meta: &ColumnChunkMetaData) -> bool {
    if col_meta.dictionary_page_offset().is_none() {
        return false;
    }
    if let Some(mask) = col_meta.page_encoding_stats_mask() {
        return mask.is_only(Encoding::PLAIN_DICTIONARY) || mask.is_only(Encoding::RLE_DICTIONARY);
    }
    if let Some(stats) = col_meta.page_encoding_stats() {
        let mut saw_data_page = false;
        for stat in stats {
            if stat.count > 0
                && matches!(stat.page_type, PageType::DATA_PAGE | PageType::DATA_PAGE_V2)
            {
                saw_data_page = true;
                if !matches!(
                    stat.encoding,
                    Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY
                ) {
                    return false;
                }
            }
        }
        return saw_data_page;
    }
    false
}

/// Three-valued SQL / Kleene boolean result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TriBool {
    False,
    True,
    Null,
}

impl TriBool {
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::False, _) | (_, Self::False) => Self::False,
            (Self::True, Self::True) => Self::True,
            _ => Self::Null,
        }
    }

    fn is_true(self) -> bool {
        matches!(self, Self::True)
    }
}

#[derive(Debug, Clone)]
enum BoundScalar {
    Null,
    Boolean(bool),
    Int32(i32),
    Int64(i64),
    Float16(f16),
    Float(f32),
    Double(f64),
    ByteArray(Bytes),
    FixedLenByteArray(Bytes),
}

/// A [`PushdownExpr`] bound to a specific column's Parquet physical and Arrow
/// logical types.
#[derive(Debug, Clone)]
enum BoundExpr {
    Compare { op: CompareOp, value: BoundScalar },
    And(Vec<BoundExpr>),
}

impl BoundExpr {
    /// Binds `expr` against `col_desc` and `arrow_type`, returning `None` if any
    /// sub-expression or scalar type is not supported for encoded pushdown.
    fn bind(
        expr: &PushdownExpr,
        col_desc: &ColumnDescriptor,
        arrow_type: &ArrowType,
    ) -> Option<Self> {
        match expr {
            PushdownExpr::Compare { op, value } => {
                let (arr, _) = value.get();
                Some(Self::Compare {
                    op: *op,
                    value: BoundScalar::bind(arr, col_desc, arrow_type)?,
                })
            }
            PushdownExpr::And(children) => children
                .iter()
                .map(|c| Self::bind(c, col_desc, arrow_type))
                .collect::<Option<Vec<_>>>()
                .map(Self::And),
        }
    }

    /// Evaluates this expression on a `NULL` column value under 3-valued logic.
    fn eval_null(&self) -> TriBool {
        match self {
            Self::Compare {
                op: CompareOp::Eq, ..
            } => TriBool::Null,
            Self::And(children) => children
                .iter()
                .fold(TriBool::True, |acc, child| acc.and(child.eval_null())),
        }
    }

    fn eval_dict(
        &self,
        col_desc: &ColumnDescriptor,
        buf: &Bytes,
        num_values: usize,
        encoding: Encoding,
    ) -> Result<DictMatch> {
        if !matches!(
            encoding,
            Encoding::PLAIN | Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY
        ) {
            return Err(nyi_err!(
                "Invalid/Unsupported encoding type for dictionary: {encoding}"
            ));
        }

        match self {
            Self::And(children) => {
                let mut acc = DictMatch::All;
                for child in children {
                    acc = acc.and(child.eval_dict(col_desc, buf, num_values, encoding)?);
                    if matches!(acc, DictMatch::None) {
                        return Ok(DictMatch::None);
                    }
                }
                Ok(acc)
            }
            Self::Compare {
                op: CompareOp::Eq,
                value,
            } => value.eval_dict_eq(col_desc, buf.as_ref(), num_values),
        }
    }
}

impl BoundScalar {
    fn bind(arr: &dyn Array, col_desc: &ColumnDescriptor, arrow_type: &ArrowType) -> Option<Self> {
        let is_var_binary =
            |dt: &ArrowType| dt.is_binary() && !matches!(dt, ArrowType::FixedSizeBinary(_));
        let scalar_type = arr.data_type();
        let compatible = scalar_type == arrow_type
            || (scalar_type.is_string() && arrow_type.is_string())
            || (is_var_binary(scalar_type) && is_var_binary(arrow_type));
        if !compatible {
            return None;
        }

        macro_rules! prim {
            ($ty:ty, $variant:ident) => {
                if arr.is_null(0) {
                    Some(BoundScalar::Null)
                } else {
                    Some(BoundScalar::$variant(arr.as_primitive::<$ty>().value(0)))
                }
            };
            ($ty:ty, $variant:ident, $cast:ty) => {
                if arr.is_null(0) {
                    Some(BoundScalar::Null)
                } else {
                    Some(BoundScalar::$variant(
                        arr.as_primitive::<$ty>().value(0) as $cast
                    ))
                }
            };
        }

        match (col_desc.physical_type(), scalar_type) {
            (PhysicalType::BOOLEAN, ArrowType::Boolean) => Some(if arr.is_null(0) {
                BoundScalar::Null
            } else {
                BoundScalar::Boolean(arr.as_boolean().value(0))
            }),
            (PhysicalType::INT32, ArrowType::Int8) => prim!(Int8Type, Int32, i32),
            (PhysicalType::INT32, ArrowType::Int16) => prim!(Int16Type, Int32, i32),
            (PhysicalType::INT32, ArrowType::Int32) => prim!(Int32Type, Int32),
            (PhysicalType::INT32, ArrowType::UInt8) => prim!(UInt8Type, Int32, i32),
            (PhysicalType::INT32, ArrowType::UInt16) => prim!(UInt16Type, Int32, i32),
            (PhysicalType::INT32, ArrowType::UInt32) => prim!(UInt32Type, Int32, i32),
            (PhysicalType::INT32, ArrowType::Date32) => prim!(Date32Type, Int32),
            (PhysicalType::INT32, ArrowType::Time32(TimeUnit::Second)) => {
                prim!(Time32SecondType, Int32)
            }
            (PhysicalType::INT32, ArrowType::Time32(TimeUnit::Millisecond)) => {
                prim!(Time32MillisecondType, Int32)
            }
            (PhysicalType::INT32, ArrowType::Decimal32(_, _)) => prim!(Decimal32Type, Int32),
            (PhysicalType::INT64, ArrowType::Int64) => prim!(Int64Type, Int64),
            (PhysicalType::INT64, ArrowType::UInt64) => prim!(UInt64Type, Int64, i64),
            (PhysicalType::INT64, ArrowType::Time64(TimeUnit::Microsecond)) => {
                prim!(Time64MicrosecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Time64(TimeUnit::Nanosecond)) => {
                prim!(Time64NanosecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Timestamp(TimeUnit::Second, _)) => {
                prim!(TimestampSecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Timestamp(TimeUnit::Millisecond, _)) => {
                prim!(TimestampMillisecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Timestamp(TimeUnit::Microsecond, _)) => {
                prim!(TimestampMicrosecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Timestamp(TimeUnit::Nanosecond, _)) => {
                prim!(TimestampNanosecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Duration(TimeUnit::Second)) => {
                prim!(DurationSecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Duration(TimeUnit::Millisecond)) => {
                prim!(DurationMillisecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Duration(TimeUnit::Microsecond)) => {
                prim!(DurationMicrosecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Duration(TimeUnit::Nanosecond)) => {
                prim!(DurationNanosecondType, Int64)
            }
            (PhysicalType::INT64, ArrowType::Decimal64(_, _)) => prim!(Decimal64Type, Int64),
            (PhysicalType::FLOAT, ArrowType::Float32) => prim!(Float32Type, Float),
            (PhysicalType::DOUBLE, ArrowType::Float64) => prim!(Float64Type, Double),
            (PhysicalType::BYTE_ARRAY, ArrowType::Utf8) => Some(if arr.is_null(0) {
                BoundScalar::Null
            } else {
                BoundScalar::ByteArray(Bytes::copy_from_slice(
                    arr.as_string::<i32>().value(0).as_bytes(),
                ))
            }),
            (PhysicalType::BYTE_ARRAY, ArrowType::LargeUtf8) => Some(if arr.is_null(0) {
                BoundScalar::Null
            } else {
                BoundScalar::ByteArray(Bytes::copy_from_slice(
                    arr.as_string::<i64>().value(0).as_bytes(),
                ))
            }),
            (PhysicalType::BYTE_ARRAY, ArrowType::Utf8View) => Some(if arr.is_null(0) {
                BoundScalar::Null
            } else {
                BoundScalar::ByteArray(Bytes::copy_from_slice(
                    arr.as_string_view().value(0).as_bytes(),
                ))
            }),
            (PhysicalType::BYTE_ARRAY, ArrowType::Binary) => Some(if arr.is_null(0) {
                BoundScalar::Null
            } else {
                BoundScalar::ByteArray(Bytes::copy_from_slice(arr.as_binary::<i32>().value(0)))
            }),
            (PhysicalType::BYTE_ARRAY, ArrowType::LargeBinary) => Some(if arr.is_null(0) {
                BoundScalar::Null
            } else {
                BoundScalar::ByteArray(Bytes::copy_from_slice(arr.as_binary::<i64>().value(0)))
            }),
            (PhysicalType::BYTE_ARRAY, ArrowType::BinaryView) => Some(if arr.is_null(0) {
                BoundScalar::Null
            } else {
                BoundScalar::ByteArray(Bytes::copy_from_slice(arr.as_binary_view().value(0)))
            }),
            (PhysicalType::FIXED_LEN_BYTE_ARRAY, ArrowType::Float16)
                if col_desc.type_length() == 2 =>
            {
                prim!(Float16Type, Float16, f16)
            }
            (PhysicalType::FIXED_LEN_BYTE_ARRAY, ArrowType::FixedSizeBinary(len))
                if *len > 0 && col_desc.type_length() == *len =>
            {
                Some(if arr.is_null(0) {
                    BoundScalar::Null
                } else {
                    BoundScalar::FixedLenByteArray(Bytes::copy_from_slice(
                        arr.as_fixed_size_binary().value(0),
                    ))
                })
            }
            _ => None,
        }
    }

    fn eval_dict_eq(
        &self,
        col_desc: &ColumnDescriptor,
        raw: &[u8],
        num_values: usize,
    ) -> Result<DictMatch> {
        match self {
            Self::Null => Ok(DictMatch::None),
            Self::Boolean(target) => {
                let required = num_values.div_ceil(8);
                if raw.len() < required {
                    return Err(eof_err!(
                        "Dictionary page truncated: need {required} bytes for {num_values} booleans, got {}",
                        raw.len()
                    ));
                }
                let matches: Vec<u32> = (0..num_values)
                    .filter(|&i| ((raw[i / 8] >> (i % 8)) & 1 != 0) == *target)
                    .map(|i| i as u32)
                    .collect();
                Ok(DictMatch::from_matches(num_values, &matches))
            }
            Self::Int32(target) => {
                DictMatch::from_fixed_width_eq::<4>(raw, num_values, target.to_le_bytes())
            }
            Self::Int64(target) => {
                DictMatch::from_fixed_width_eq::<8>(raw, num_values, target.to_le_bytes())
            }
            // Bitwise equality matches `arrow_ord::cmp::eq` (IEEE 754 totalOrder).
            Self::Float16(target) => {
                DictMatch::from_fixed_width_eq::<2>(raw, num_values, target.to_le_bytes())
            }
            Self::Float(target) => {
                DictMatch::from_fixed_width_eq::<4>(raw, num_values, target.to_le_bytes())
            }
            Self::Double(target) => {
                DictMatch::from_fixed_width_eq::<8>(raw, num_values, target.to_le_bytes())
            }
            Self::ByteArray(target) => {
                let target = target.as_ref();
                let mut matches = Vec::new();
                let mut offset = 0usize;
                for i in 0..num_values {
                    let len_end = offset
                        .checked_add(4)
                        .ok_or_else(|| general_err!("byte array dictionary offset overflow"))?;
                    if len_end > raw.len() {
                        return Err(eof_err!("Dictionary page truncated at entry {i}"));
                    }
                    let len = u32::from_le_bytes(raw[offset..len_end].try_into().unwrap()) as usize;
                    let data_end = len_end
                        .checked_add(len)
                        .ok_or_else(|| general_err!("byte array dictionary length overflow"))?;
                    if data_end > raw.len() {
                        return Err(eof_err!("Dictionary page truncated at entry {i}"));
                    }
                    if &raw[len_end..data_end] == target {
                        matches.push(i as u32);
                    }
                    offset = data_end;
                }
                Ok(DictMatch::from_matches(num_values, &matches))
            }
            Self::FixedLenByteArray(target) => {
                let type_len = usize::try_from(col_desc.type_length())
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| {
                        general_err!(
                            "invalid FIXED_LEN_BYTE_ARRAY type_length {}",
                            col_desc.type_length()
                        )
                    })?;
                let target = target.as_ref();
                let required = num_values
                    .checked_mul(type_len)
                    .ok_or_else(|| general_err!("dictionary size overflow"))?;
                if raw.len() < required {
                    return Err(eof_err!(
                        "Dictionary page truncated: need {required} bytes, got {}",
                        raw.len()
                    ));
                }
                let matches: Vec<u32> = raw[..required]
                    .chunks_exact(type_len)
                    .enumerate()
                    .filter_map(|(i, chunk)| (chunk == target).then_some(i as u32))
                    .collect();
                Ok(DictMatch::from_matches(num_values, &matches))
            }
        }
    }
}

#[derive(Debug, Clone)]
enum DictMatch {
    None,
    Single(u32),
    Bitmap(BooleanBuffer),
    All,
}

impl DictMatch {
    fn from_matches(num_values: usize, matches: &[u32]) -> Self {
        if num_values == 0 || matches.is_empty() {
            return Self::None;
        }
        match matches.len() {
            n if n == num_values => Self::All,
            1 => Self::Single(matches[0]),
            _ => {
                let mut builder = BooleanBufferBuilder::new(num_values);
                builder.append_n(num_values, false);
                for &idx in matches {
                    builder.set_bit(idx as usize, true);
                }
                Self::Bitmap(builder.finish())
            }
        }
    }

    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, _) | (_, Self::None) => Self::None,
            (Self::All, x) | (x, Self::All) => x,
            (Self::Single(a), Self::Single(b)) => {
                if a == b {
                    Self::Single(a)
                } else {
                    Self::None
                }
            }
            (Self::Single(idx), Self::Bitmap(bits)) | (Self::Bitmap(bits), Self::Single(idx)) => {
                if bits.value(idx as usize) {
                    Self::Single(idx)
                } else {
                    Self::None
                }
            }
            (Self::Bitmap(a), Self::Bitmap(b)) => {
                let combined = &a & &b;
                match combined.count_set_bits() {
                    0 => Self::None,
                    n if n == combined.len() => Self::All,
                    1 => Self::Single(combined.set_indices().next().unwrap() as u32),
                    _ => Self::Bitmap(combined),
                }
            }
        }
    }

    #[inline]
    fn matches(&self, idx: u32) -> bool {
        match self {
            Self::None => false,
            Self::Single(target) => idx == *target,
            Self::Bitmap(bits) => bits.value(idx as usize),
            Self::All => true,
        }
    }

    fn from_fixed_width_eq<const N: usize>(
        raw: &[u8],
        num_values: usize,
        target: [u8; N],
    ) -> Result<Self> {
        let required = num_values
            .checked_mul(N)
            .ok_or_else(|| general_err!("dictionary size overflow"))?;
        if raw.len() < required {
            return Err(eof_err!(
                "Dictionary page truncated: need {required} bytes, got {}",
                raw.len()
            ));
        }
        let matches: Vec<u32> = raw[..required]
            .as_chunks::<N>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, chunk)| (*chunk == target).then_some(i as u32))
            .collect();
        Ok(Self::from_matches(num_values, &matches))
    }

    fn eval_rle(
        &self,
        rle: &mut RleDecoder,
        count: usize,
        dict_len: u32,
        out: &mut BooleanBufferBuilder,
    ) -> Result<()> {
        fn pack(indices: &[u32], out: &mut BooleanBufferBuilder, mut f: impl FnMut(u32) -> bool) {
            let (chunks, rem) = indices.as_chunks::<64>();
            for chunk in chunks {
                let mut word = 0u64;
                for (i, &idx) in chunk.iter().enumerate() {
                    word |= (f(idx) as u64) << i;
                }
                out.append_word(word, 64);
            }
            if !rem.is_empty() {
                let mut word = 0u64;
                for (i, &idx) in rem.iter().enumerate() {
                    word |= (f(idx) as u64) << i;
                }
                out.append_word(word, rem.len());
            }
        }

        let visited = rle.visit_runs(count, |run| match run {
            RleRun::Rle(idx, run_len) => {
                if idx >= dict_len {
                    return Err(general_err!(
                        "Dictionary index {idx} out of bounds for dictionary of length {dict_len}"
                    ));
                }
                out.append_n(run_len, self.matches(idx));
                Ok(())
            }
            RleRun::Packed(indices) => {
                let max_idx = indices.iter().copied().fold(0u32, u32::max);
                if max_idx >= dict_len {
                    return Err(general_err!(
                        "Dictionary index {max_idx} out of bounds for dictionary of length {dict_len}"
                    ));
                }
                match self {
                    Self::None => out.append_n(indices.len(), false),
                    Self::All => out.append_n(indices.len(), true),
                    Self::Single(target) => pack(indices, out, |idx| idx == *target),
                    Self::Bitmap(bits) => pack(indices, out, |idx| bits.value(idx as usize)),
                }
                Ok(())
            }
        })?;
        if visited != count {
            return Err(general_err!(
                "Expected {count} dictionary indices, decoded {visited}"
            ));
        }
        Ok(())
    }
}

/// [`ColumnValueDecoder`] that evaluates a [`BoundExpr`] directly on dictionary-encoded
/// Parquet pages (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`) into a [`BooleanBufferBuilder`]
/// without materializing Arrow arrays.
struct FilterValueDecoder {
    col_desc: ColumnDescPtr,
    expr: BoundExpr,
    dict: Option<(DictMatch, u32)>,
    page: Option<PageFilterDecoder>,
}

enum PageFilterDecoder {
    Empty,
    Const(bool),
    Dict(RleDecoder),
}

impl FilterValueDecoder {
    fn with_expr(col_desc: ColumnDescPtr, expr: BoundExpr) -> Self {
        Self {
            col_desc,
            expr,
            dict: None,
            page: None,
        }
    }

    /// Returns `Some(val)` if every row in an all-dictionary column chunk
    /// evaluates to the constant `val`, allowing all data pages to be skipped.
    fn const_dict_chunk_result(&self, null_matches: bool) -> Option<bool> {
        let (dict_match, _) = self.dict.as_ref()?;
        if matches!(dict_match, DictMatch::None) && !null_matches {
            Some(false)
        } else if matches!(dict_match, DictMatch::All)
            && (null_matches || self.col_desc.max_def_level() == 0)
        {
            Some(true)
        } else {
            None
        }
    }
}

impl ColumnValueDecoder for FilterValueDecoder {
    type Buffer = BooleanBufferBuilder;

    fn new(col: &ColumnDescPtr) -> Self {
        Self::with_expr(col.clone(), BoundExpr::And(Vec::new()))
    }

    fn set_dict(
        &mut self,
        buf: Bytes,
        num_values: u32,
        encoding: Encoding,
        _is_sorted: bool,
    ) -> Result<()> {
        let dict_match =
            self.expr
                .eval_dict(self.col_desc.as_ref(), &buf, num_values as usize, encoding)?;
        self.dict = Some((dict_match, num_values));
        Ok(())
    }

    fn set_data(
        &mut self,
        encoding: Encoding,
        data: Bytes,
        _num_levels: usize,
        num_values: Option<usize>,
    ) -> Result<()> {
        self.page = Some(match encoding {
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                let (dict_match, _) = self.dict.as_ref().ok_or_else(|| {
                    general_err!(
                        "Dictionary-encoded data page encountered without a dictionary page"
                    )
                })?;
                if num_values == Some(0) || matches!(dict_match, DictMatch::None) {
                    PageFilterDecoder::Const(false)
                } else if matches!(dict_match, DictMatch::All) {
                    PageFilterDecoder::Const(true)
                } else if data.is_empty() {
                    PageFilterDecoder::Empty
                } else {
                    let bit_width = data[0];
                    if bit_width > MAX_RLE_DICTIONARY_BIT_WIDTH {
                        return Err(general_err!(
                            "Invalid or corrupted RLE bit width {bit_width}. Max allowed is {MAX_RLE_DICTIONARY_BIT_WIDTH}"
                        ));
                    }
                    let mut dec = RleDecoder::new(bit_width);
                    dec.set_data(data.slice(1..))?;
                    PageFilterDecoder::Dict(dec)
                }
            }
            other => {
                return Err(nyi_err!(
                    "Unsupported encoding {other} for encoded filter pushdown"
                ));
            }
        });
        Ok(())
    }

    fn read(&mut self, out: &mut Self::Buffer, num_values: usize) -> Result<usize> {
        if num_values == 0 {
            return Ok(0);
        }
        let page = self
            .page
            .as_mut()
            .ok_or_else(|| general_err!("no data page set on FilterValueDecoder"))?;
        match page {
            PageFilterDecoder::Empty => {
                return Err(general_err!("dictionary index page is empty"));
            }
            PageFilterDecoder::Const(val) => {
                out.append_n(num_values, *val);
            }
            PageFilterDecoder::Dict(rle) => {
                let (dict_match, dict_len) = self.dict.as_ref().ok_or_else(|| {
                    general_err!(
                        "Dictionary-encoded data page encountered without a dictionary page"
                    )
                })?;
                dict_match.eval_rle(rle, num_values, *dict_len, out)?;
            }
        }
        Ok(num_values)
    }

    fn skip_values(&mut self, num_values: usize) -> Result<usize> {
        if num_values == 0 {
            return Ok(0);
        }
        let page = self
            .page
            .as_mut()
            .ok_or_else(|| general_err!("no data page set on FilterValueDecoder"))?;
        match page {
            PageFilterDecoder::Empty => Err(general_err!("dictionary index page is empty")),
            PageFilterDecoder::Const(_) => Ok(num_values),
            PageFilterDecoder::Dict(rle) => {
                let skipped = rle.skip(num_values)?;
                if skipped != num_values {
                    return Err(general_err!("Truncated dictionary indices while skipping"));
                }
                Ok(skipped)
            }
        }
    }
}

type FilterColumnReader = GenericColumnReader<
    RepetitionLevelDecoderImpl,
    DefinitionLevelBufferDecoder,
    FilterValueDecoder,
>;

/// Evaluates `predicate` directly on encoded pages using
/// [`GenericColumnReader`] and [`FilterValueDecoder`].
pub(crate) fn evaluate_encoded_predicate(
    row_groups: &dyn RowGroups,
    predicate: &BoundPredicate,
    prior_selection: Option<&RowSelection>,
    strategy: RowSelectionStrategy,
    loaded_row_ranges: Option<&Arc<LoadedRowRanges>>,
    limit: Option<usize>,
) -> Result<FilterCollector> {
    let col_desc = row_groups
        .metadata()
        .file_metadata()
        .schema_descr()
        .column(predicate.leaf_idx);
    EncodedFilterEvaluator::new(col_desc, &predicate.expr, limit).evaluate(
        row_groups,
        predicate.leaf_idx,
        prior_selection,
        strategy,
        loaded_row_ranges,
    )
}

struct EncodedFilterEvaluator<'a> {
    col_desc: ColumnDescPtr,
    expr: &'a BoundExpr,
    null_matches: bool,
    def_buf: Option<DefinitionLevelBuffer>,
    non_null_out: BooleanBufferBuilder,
    collector: FilterCollector,
}

impl<'a> EncodedFilterEvaluator<'a> {
    fn new(col_desc: ColumnDescPtr, expr: &'a BoundExpr, limit: Option<usize>) -> Self {
        let max_def_level = col_desc.max_def_level();
        let def_buf =
            (max_def_level > 0).then(|| DefinitionLevelBuffer::new(&col_desc, max_def_level == 1));
        Self {
            col_desc,
            expr,
            null_matches: expr.eval_null().is_true(),
            def_buf,
            non_null_out: BooleanBufferBuilder::new(0),
            collector: FilterCollector::new(limit),
        }
    }

    fn evaluate(
        mut self,
        row_groups: &dyn RowGroups,
        leaf_idx: usize,
        prior_selection: Option<&RowSelection>,
        strategy: RowSelectionStrategy,
        loaded_row_ranges: Option<&Arc<LoadedRowRanges>>,
    ) -> Result<FilterCollector> {
        let mut remaining_selection = prior_selection.cloned();
        let rg_metas: Vec<_> = row_groups.row_groups().collect();
        debug_assert!(loaded_row_ranges.is_none() || rg_metas.len() <= 1);

        for (rg_meta, page_reader_res) in rg_metas
            .into_iter()
            .zip(row_groups.column_chunks(leaf_idx)?)
        {
            if self.collector.limit_reached()
                || remaining_selection
                    .as_ref()
                    .is_some_and(|s| !s.selects_any())
            {
                break;
            }

            let rg_rows = rg_meta.num_rows() as usize;
            let rg_sel = match remaining_selection.as_mut() {
                Some(rem) => {
                    let sel = rem.split_off(rg_rows);
                    if !sel.selects_any() {
                        continue;
                    }
                    Some(sel)
                }
                None => None,
            };

            let max_def = self.col_desc.max_def_level();
            let def_decoder =
                (max_def > 0).then(|| DefinitionLevelBufferDecoder::new(max_def, max_def == 1));
            let mut col_reader = FilterColumnReader::new_with_decoders(
                self.col_desc.clone(),
                page_reader_res?,
                FilterValueDecoder::with_expr(self.col_desc.clone(), self.expr.clone()),
                def_decoder,
                None,
            );

            if self.eval_row_group(
                &mut col_reader,
                rg_rows,
                rg_sel,
                strategy,
                loaded_row_ranges,
            )? {
                break;
            }
        }

        Ok(self.collector)
    }

    /// Evaluates one row group. Returns `true` if the match limit has been reached.
    fn eval_row_group(
        &mut self,
        col_reader: &mut FilterColumnReader,
        rg_rows: usize,
        rg_sel: Option<RowSelection>,
        strategy: RowSelectionStrategy,
        loaded_row_ranges: Option<&Arc<LoadedRowRanges>>,
    ) -> Result<bool> {
        // O(1) whole-row-group skip when the dictionary match is constant (None or All).
        col_reader.read_dictionary_if_next()?;
        if let Some(const_val) = col_reader
            .values_decoder()
            .const_dict_chunk_result(self.null_matches)
        {
            let selected = rg_sel.as_ref().map(|s| s.row_count()).unwrap_or(rg_rows);
            if selected == 0 {
                return Ok(false);
            }
            let buf = if const_val {
                BooleanBuffer::new_set(selected)
            } else {
                BooleanBuffer::new_unset(selected)
            };
            return Ok(self.collector.push(BooleanArray::new(buf, None)));
        }

        match rg_sel {
            None => self.eval_unfiltered(col_reader, rg_rows),
            Some(sel) => match strategy {
                RowSelectionStrategy::Mask => {
                    let mask = sel.trim().into_boolean_buffer();
                    let RowSelectionCursor::Mask(cursor) = RowSelectionCursor::new_mask_from_buffer(
                        mask.clone(),
                        loaded_row_ranges.cloned(),
                    ) else {
                        unreachable!()
                    };
                    self.eval_mask(col_reader, cursor, &mask)
                }
                RowSelectionStrategy::Selectors => {
                    let selected_rows = sel.row_count();
                    let mut out = BooleanBufferBuilder::new(selected_rows);
                    self.eval_selectors(col_reader, &sel, selected_rows, &mut out)?;
                    Ok(self.collector.push(BooleanArray::new(out.finish(), None)))
                }
            },
        }
    }

    fn eval_unfiltered(
        &mut self,
        col_reader: &mut FilterColumnReader,
        rg_rows: usize,
    ) -> Result<bool> {
        let mut remaining = rg_rows;
        while remaining > 0 {
            let chunk = remaining.min(UNFILTERED_CHUNK_ROWS);
            let mut out = BooleanBufferBuilder::new(chunk);
            let read = self.read_selected_rows(col_reader, chunk, &mut out)?;
            if read == 0 {
                return Err(general_err!("Expected to read {chunk} rows, read 0"));
            }
            remaining -= read;
            if self.collector.push(BooleanArray::new(out.finish(), None)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn eval_mask(
        &mut self,
        col_reader: &mut FilterColumnReader,
        mut cursor: MaskCursor,
        mask: &BooleanBuffer,
    ) -> Result<bool> {
        let mut chunk_out = BooleanBufferBuilder::new(UNFILTERED_CHUNK_ROWS);
        while !cursor.is_empty() {
            let chunk = cursor.next_chunk(UNFILTERED_CHUNK_ROWS)?;
            if chunk.initial_skip > 0 {
                let skipped = col_reader.skip_records(chunk.initial_skip)?;
                if skipped != chunk.initial_skip {
                    return Err(general_err!(
                        "Expected to skip {} rows, skipped {skipped}",
                        chunk.initial_skip
                    ));
                }
            }
            if chunk.chunk_rows == 0 {
                continue;
            }
            chunk_out.truncate(0);
            let read = self.read_selected_rows(col_reader, chunk.chunk_rows, &mut chunk_out)?;
            if read != chunk.chunk_rows {
                return Err(general_err!(
                    "Expected to read {} rows, read {read}",
                    chunk.chunk_rows
                ));
            }
            let chunk_slice = chunk_out.as_slice();
            let mut out = BooleanBufferBuilder::new(chunk.selected_rows);
            if chunk.selected_rows == chunk.chunk_rows {
                out.append_packed_range(0..chunk.chunk_rows, chunk_slice);
            } else {
                let chunk_mask = mask.slice(chunk.mask_start, chunk.chunk_rows);
                for (start, end) in chunk_mask.set_slices() {
                    out.append_packed_range(start..end, chunk_slice);
                }
            }
            if self.collector.push(BooleanArray::new(out.finish(), None)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn eval_selectors(
        &mut self,
        col_reader: &mut FilterColumnReader,
        sel: &RowSelection,
        selected_rows: usize,
        out: &mut BooleanBufferBuilder,
    ) -> Result<()> {
        for &selector in sel.iter() {
            if out.len() == selected_rows {
                break;
            }
            if selector.row_count == 0 {
                continue;
            }
            if selector.skip {
                let skipped = col_reader.skip_records(selector.row_count)?;
                if skipped != selector.row_count {
                    return Err(general_err!(
                        "Expected to skip {} rows, skipped {skipped}",
                        selector.row_count
                    ));
                }
            } else {
                let read = self.read_selected_rows(col_reader, selector.row_count, out)?;
                if read != selector.row_count {
                    return Err(general_err!(
                        "Expected to read {} rows, read {read}",
                        selector.row_count
                    ));
                }
            }
        }
        if out.len() != selected_rows {
            return Err(general_err!(
                "Internal Error: evaluated {} selected rows, expected {selected_rows}",
                out.len()
            ));
        }
        Ok(())
    }

    fn read_selected_rows(
        &mut self,
        col_reader: &mut FilterColumnReader,
        row_count: usize,
        out: &mut BooleanBufferBuilder,
    ) -> Result<usize> {
        let Some(def_buf) = self.def_buf.as_mut() else {
            let (records, _, _) = col_reader.read_records(row_count, None, None, out)?;
            return Ok(records);
        };

        self.non_null_out.truncate(0);
        let (records, non_nulls, _) =
            col_reader.read_records(row_count, Some(def_buf), None, &mut self.non_null_out)?;
        let bitmask = def_buf.consume_bitmask();
        let _ = def_buf.consume_levels();
        if records == 0 {
            return Ok(0);
        }
        if non_nulls == 0 {
            out.append_n(records, self.null_matches);
            return Ok(records);
        }
        if non_nulls == records || bitmask.is_none() {
            out.append_packed_range(0..records, self.non_null_out.as_slice());
            return Ok(records);
        }

        let valid = BooleanBuffer::new(bitmask.unwrap(), 0, records);
        let non_null_slice = self.non_null_out.as_slice();
        let mut prev_end = 0usize;
        let mut value_idx = 0usize;
        for (start, end) in valid.set_slices() {
            if start > prev_end {
                out.append_n(start - prev_end, self.null_matches);
            }
            let run_len = end - start;
            out.append_packed_range(value_idx..value_idx + run_len, non_null_slice);
            value_idx += run_len;
            prev_end = end;
        }
        if prev_end < records {
            out.append_n(records - prev_end, self.null_matches);
        }
        Ok(records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DecodeResult;
    use crate::arrow::ArrowWriter;
    use crate::arrow::arrow_reader::{
        ArrowPredicate, ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions,
        ParquetRecordBatchReaderBuilder, RowFilter, RowSelectionPolicy, RowSelector,
    };
    use crate::arrow::push_decoder::ParquetPushDecoderBuilder;
    use crate::file::metadata::PageIndexPolicy;
    use crate::file::properties::{WriterProperties, WriterVersion};
    use crate::schema::types::{ColumnPath, Type};
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::{
        ArrayRef, Date32Array, FixedSizeBinaryArray, Float16Array, Float32Array, Float64Array,
        Int8Array, Int32Array, Int64Array, RecordBatch, Scalar, StringArray, StringViewArray,
        TimestampMicrosecondArray, UInt32Array, new_null_array,
    };
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn write_parquet(batch: &RecordBatch, props: WriterProperties) -> Bytes {
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
        Bytes::from(buf)
    }

    fn read_ids(
        data: Bytes,
        filter: RowFilter,
        selection: Option<RowSelection>,
        limit: Option<usize>,
        policy: RowSelectionPolicy,
        use_push: bool,
    ) -> Vec<Option<i32>> {
        let batches = if !use_push {
            let mut b = ParquetRecordBatchReaderBuilder::try_new(data)
                .unwrap()
                .with_batch_size(64)
                .with_row_filter(filter)
                .with_row_selection_policy(policy);
            if let Some(s) = selection {
                b = b.with_row_selection(s);
            }
            if let Some(l) = limit {
                b = b.with_limit(l);
            }
            b.build().unwrap().map(|r| r.unwrap()).collect::<Vec<_>>()
        } else {
            let meta = ArrowReaderMetadata::load(&data, Default::default()).unwrap();
            let mut b = ParquetPushDecoderBuilder::new_with_metadata(meta)
                .with_batch_size(64)
                .with_row_filter(filter)
                .with_row_selection_policy(policy);
            if let Some(s) = selection {
                b = b.with_row_selection(s);
            }
            if let Some(l) = limit {
                b = b.with_limit(l);
            }
            let mut dec = b.build().unwrap();
            let mut out = Vec::new();
            loop {
                match dec.try_decode().unwrap() {
                    DecodeResult::NeedsData(ranges) => {
                        let bufs = ranges
                            .iter()
                            .map(|r| data.slice(r.start as usize..r.end as usize))
                            .collect();
                        dec.push_ranges(ranges, bufs).unwrap();
                    }
                    DecodeResult::Data(batch) => out.push(batch),
                    DecodeResult::Finished => break,
                }
            }
            out
        };
        batches
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Int32Type>().iter())
            .collect()
    }

    fn eq_arr(arr: impl Array + 'static) -> PushdownExpr {
        PushdownExpr::eq(Scalar::new(Arc::new(arr) as ArrayRef))
    }

    fn eq_str(s: &str) -> PushdownExpr {
        eq_arr(StringArray::from(vec![s]))
    }

    fn eq_i32(v: i32) -> PushdownExpr {
        eq_arr(Int32Array::from(vec![v]))
    }

    fn eq_i64(v: i64) -> PushdownExpr {
        eq_arr(Int64Array::from(vec![v]))
    }

    fn panic_on_eval(projection: ProjectionMask, expr: PushdownExpr) -> Box<dyn ArrowPredicate> {
        Box::new(
            ArrowPredicateFn::new(projection, |_| {
                panic!("ArrowPredicate::evaluate should not be called for encoded pushdown")
            })
            .with_pushdown_expr(expr),
        )
    }

    fn ids_where(n: usize, mut f: impl FnMut(usize) -> bool) -> Vec<Option<i32>> {
        (0..n).filter(|&i| f(i)).map(|i| Some(i as i32)).collect()
    }

    #[test]
    fn dict_pushdown_sync_push_v1_v2_and_all_null_pages() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let mut tags: Vec<Option<&str>> = (0..400)
            .map(|i| [None, Some("alpha"), Some("beta"), Some("gamma")][i % 4])
            .collect();
        tags.extend(std::iter::repeat_n(None, 200)); // trailing all-null page
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..600).collect::<Vec<_>>())),
                Arc::new(StringArray::from(tags.clone())),
            ],
        )
        .unwrap();

        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let data = write_parquet(
                &batch,
                WriterProperties::builder()
                    .set_writer_version(version)
                    .set_dictionary_enabled(true)
                    .set_data_page_row_count_limit(200)
                    .set_max_row_group_row_count(Some(400))
                    .build(),
            );
            let meta = ArrowReaderMetadata::load(&data, Default::default()).unwrap();
            let mask = ProjectionMask::leaves(meta.parquet_schema(), [1]);

            for (needle, expected) in [
                ("beta", ids_where(600, |i| tags[i] == Some("beta"))),
                ("not_present", vec![]),
            ] {
                for policy in [RowSelectionPolicy::Selectors, RowSelectionPolicy::Mask] {
                    for use_push in [false, true] {
                        assert_eq!(
                            read_ids(
                                data.clone(),
                                RowFilter::new(vec![panic_on_eval(mask.clone(), eq_str(needle))]),
                                None,
                                None,
                                policy,
                                use_push,
                            ),
                            expected
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dict_pushdown_physical_and_logical_types_with_float_total_order() {
        let n = 200usize;
        let c_i32: Vec<_> = (0..n)
            .map(|i| (i % 5 != 0).then_some((i % 3) as i32 * 10))
            .collect();
        let c_i64: Vec<_> = (0..n)
            .map(|i| (i % 6 != 0).then_some((i % 3) as i64 * 1000))
            .collect();
        let c_f32: Vec<_> = (0..n)
            .map(|i| [None, Some(-0.0_f32), Some(0.0_f32), Some(f32::NAN)][i % 4])
            .collect();
        let c_f64: Vec<_> = (0..n)
            .map(|i| [None, Some(-0.0_f64), Some(0.0_f64), Some(f64::NAN)][i % 4])
            .collect();
        let c_f16: Vec<_> = (0..n)
            .map(|i| [None, Some(f16::NEG_ZERO), Some(f16::ZERO), Some(f16::NAN)][i % 4])
            .collect();
        let flba_vals: Vec<_> = (0..n)
            .map(|i| [None, Some(*b"aaaa"), Some(*b"bbbb")][i % 3])
            .collect();
        let c_flba = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            flba_vals.iter().map(|v| v.as_ref().map(|a| a.as_slice())),
            4,
        )
        .unwrap();
        let c_i8: Vec<_> = (0..n)
            .map(|i| [None, Some(-1i8), Some(127i8)][i % 3])
            .collect();
        let c_u32: Vec<_> = (0..n)
            .map(|i| [None, Some(0u32), Some(u32::MAX)][i % 3])
            .collect();
        let c_d32: Vec<_> = (0..n)
            .map(|i| [None, Some(100), Some(200)][i % 3])
            .collect();
        let c_ts: Vec<_> = (0..n)
            .map(|i| [None, Some(1_000_000i64), Some(2_000_000i64)][i % 3])
            .collect();
        let c_sv: Vec<_> = (0..n)
            .map(|i| [None, Some("hit"), Some("miss")][i % 3])
            .collect();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("c_i32", DataType::Int32, true),
            Field::new("c_i64", DataType::Int64, true),
            Field::new("c_f32", DataType::Float32, true),
            Field::new("c_f64", DataType::Float64, true),
            Field::new("c_f16", DataType::Float16, true),
            Field::new("c_flba", DataType::FixedSizeBinary(4), true),
            Field::new("c_i8", DataType::Int8, true),
            Field::new("c_u32", DataType::UInt32, true),
            Field::new("c_d32", DataType::Date32, true),
            Field::new(
                "c_ts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                true,
            ),
            Field::new("c_sv", DataType::Utf8View, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..n as i32).collect::<Vec<_>>())),
                Arc::new(Int32Array::from(c_i32.clone())),
                Arc::new(Int64Array::from(c_i64.clone())),
                Arc::new(Float32Array::from(c_f32.clone())),
                Arc::new(Float64Array::from(c_f64.clone())),
                Arc::new(Float16Array::from(c_f16.clone())),
                Arc::new(c_flba),
                Arc::new(Int8Array::from(c_i8.clone())),
                Arc::new(UInt32Array::from(c_u32.clone())),
                Arc::new(Date32Array::from(c_d32.clone())),
                Arc::new(TimestampMicrosecondArray::from(c_ts.clone())),
                Arc::new(StringViewArray::from(c_sv.clone())),
            ],
        )
        .unwrap();

        let prior =
            RowSelection::from_boolean_buffer(BooleanBuffer::collect_bool(n, |i| i % 2 == 0));

        let data = write_parquet(
            &batch,
            WriterProperties::builder()
                .set_dictionary_enabled(true)
                .build(),
        );
        let meta = ArrowReaderMetadata::load(&data, Default::default()).unwrap();
        let ps = meta.parquet_schema();

        let cases: Vec<(usize, PushdownExpr, Vec<Option<i32>>)> = vec![
            (
                1,
                eq_i32(20),
                ids_where(n, |i| i % 2 == 0 && c_i32[i] == Some(20)),
            ),
            (
                1,
                PushdownExpr::eq(Scalar::new(new_null_array(&DataType::Int32, 1))),
                vec![],
            ),
            (
                2,
                eq_i64(2000),
                ids_where(n, |i| i % 2 == 0 && c_i64[i] == Some(2000)),
            ),
            (
                3,
                eq_arr(Float32Array::from(vec![0.0_f32])),
                ids_where(n, |i| {
                    i % 2 == 0 && c_f32[i].is_some_and(|x| x.to_bits() == 0.0_f32.to_bits())
                }),
            ),
            (
                3,
                eq_arr(Float32Array::from(vec![f32::NAN])),
                ids_where(n, |i| {
                    i % 2 == 0 && c_f32[i].is_some_and(|x| x.to_bits() == f32::NAN.to_bits())
                }),
            ),
            (
                4,
                eq_arr(Float64Array::from(vec![-0.0_f64])),
                ids_where(n, |i| {
                    i % 2 == 0 && c_f64[i].is_some_and(|x| x.to_bits() == (-0.0_f64).to_bits())
                }),
            ),
            (
                5,
                eq_arr(Float16Array::from(vec![f16::NAN])),
                ids_where(n, |i| {
                    i % 2 == 0 && c_f16[i].is_some_and(|x| x.to_bits() == f16::NAN.to_bits())
                }),
            ),
            (
                6,
                eq_arr(
                    FixedSizeBinaryArray::try_from_iter([b"bbbb".as_slice()].into_iter()).unwrap(),
                ),
                ids_where(n, |i| i % 2 == 0 && flba_vals[i] == Some(*b"bbbb")),
            ),
            (
                7,
                eq_arr(Int8Array::from(vec![-1i8])),
                ids_where(n, |i| i % 2 == 0 && c_i8[i] == Some(-1)),
            ),
            (
                8,
                eq_arr(UInt32Array::from(vec![u32::MAX])),
                ids_where(n, |i| i % 2 == 0 && c_u32[i] == Some(u32::MAX)),
            ),
            (
                9,
                eq_arr(Date32Array::from(vec![200])),
                ids_where(n, |i| i % 2 == 0 && c_d32[i] == Some(200)),
            ),
            (
                10,
                eq_arr(TimestampMicrosecondArray::from(vec![2_000_000i64])),
                ids_where(n, |i| i % 2 == 0 && c_ts[i] == Some(2_000_000)),
            ),
            (
                11,
                eq_arr(StringViewArray::from(vec!["hit"])),
                ids_where(n, |i| i % 2 == 0 && c_sv[i] == Some("hit")),
            ),
        ];

        for (col, expr, expected) in cases {
            assert_eq!(
                read_ids(
                    data.clone(),
                    RowFilter::new(vec![panic_on_eval(ProjectionMask::leaves(ps, [col]), expr)]),
                    Some(prior.clone()),
                    None,
                    RowSelectionPolicy::Mask,
                    false,
                ),
                expected,
                "col={col}"
            );
        }

        // Zero-length FLBA is rejected by BoundExpr::bind and eval_dict_eq.
        let flba0_desc = ColumnDescriptor::new(
            Arc::new(
                Type::primitive_type_builder("z", PhysicalType::FIXED_LEN_BYTE_ARRAY)
                    .with_length(0)
                    .build()
                    .unwrap(),
            ),
            0,
            0,
            ColumnPath::from("z"),
        );
        let z_expr = eq_arr(FixedSizeBinaryArray::try_from_iter([&[][..]].into_iter()).unwrap());
        assert!(BoundExpr::bind(&z_expr, &flba0_desc, &DataType::FixedSizeBinary(0)).is_none());
        assert!(
            BoundScalar::FixedLenByteArray(Bytes::new())
                .eval_dict_eq(&flba0_desc, &[], 1)
                .is_err()
        );
    }

    #[test]
    fn dict_pushdown_and_selection_limit_fallback_and_mixed_overflow() {
        let n = 400usize;
        let a_vals: Vec<_> = (0..n)
            .map(|i| [None, Some("k1"), Some("k2"), Some("k3")][i % 4])
            .collect();
        let b_vals: Vec<_> = (0..n)
            .map(|i| (i % 3 != 0).then_some((i % 2) as i32))
            .collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..n as i32).collect::<Vec<_>>())),
                Arc::new(StringArray::from(a_vals.clone())),
                Arc::new(Int32Array::from(b_vals.clone())),
            ],
        )
        .unwrap();

        let data = write_parquet(
            &batch,
            WriterProperties::builder()
                .set_dictionary_enabled(true)
                .set_data_page_size_limit(128)
                .build(),
        );
        let meta = ArrowReaderMetadata::load(&data, Default::default()).unwrap();
        let ps = meta.parquet_schema();
        let mask_a = ProjectionMask::leaves(ps, [1]);
        let mask_b = ProjectionMask::leaves(ps, [2]);

        // Prior selection + cross-column AND + limit (sync & push).
        let prior = RowSelection::from(vec![
            RowSelector::skip(40),
            RowSelector::select(160),
            RowSelector::skip(80),
            RowSelector::select(120),
        ]);
        let expected: Vec<_> = ids_where(n, |i| {
            ((40..200).contains(&i) || (280..400).contains(&i))
                && a_vals[i] == Some("k2")
                && b_vals[i] == Some(1)
        })
        .into_iter()
        .take(15)
        .collect();
        for use_push in [false, true] {
            let filter = RowFilter::new(vec![
                panic_on_eval(mask_a.clone(), eq_str("k2")),
                panic_on_eval(mask_b.clone(), eq_i32(1)),
            ]);
            assert_eq!(
                read_ids(
                    data.clone(),
                    filter,
                    Some(prior.clone()),
                    Some(15),
                    RowSelectionPolicy::Mask,
                    use_push
                ),
                expected
            );
        }

        // Fused contradictory AND => empty; empty And => all rows including nulls.
        let fused = RowFilter::new(vec![
            panic_on_eval(mask_a.clone(), eq_str("k1")),
            panic_on_eval(mask_a.clone(), eq_str("k2")),
        ]);
        assert!(
            read_ids(
                data.clone(),
                fused,
                None,
                None,
                RowSelectionPolicy::Selectors,
                true
            )
            .is_empty()
        );
        assert_eq!(
            read_ids(
                data.clone(),
                RowFilter::new(vec![panic_on_eval(
                    mask_a.clone(),
                    PushdownExpr::and(vec![])
                )]),
                None,
                None,
                RowSelectionPolicy::Selectors,
                false,
            )
            .len(),
            n
        );

        // Scalar type mismatch and unsupported encoding (PLAIN) fall back cleanly.
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        let mismatch = ArrowPredicateFn::new(mask_b, move |b| {
            calls_c.fetch_add(1, Ordering::Relaxed);
            Ok(b.column(0)
                .as_primitive::<Int32Type>()
                .iter()
                .map(|v| Some(v == Some(1)))
                .collect())
        })
        .with_pushdown_expr(eq_i64(1));
        assert_eq!(
            read_ids(
                data,
                RowFilter::new(vec![Box::new(mismatch)]),
                None,
                None,
                RowSelectionPolicy::Selectors,
                false
            ),
            ids_where(n, |i| b_vals[i] == Some(1))
        );
        assert!(calls.swap(0, Ordering::Relaxed) > 0);

        let plain_data = write_parquet(
            &batch,
            WriterProperties::builder()
                .set_dictionary_enabled(false)
                .build(),
        );
        let calls_c = Arc::clone(&calls);
        let plain_pred = ArrowPredicateFn::new(mask_a, move |b| {
            calls_c.fetch_add(1, Ordering::Relaxed);
            Ok(b.column(0)
                .as_string::<i32>()
                .iter()
                .map(|v| Some(v == Some("k2")))
                .collect())
        })
        .with_pushdown_expr(eq_str("k2"));
        assert_eq!(
            read_ids(
                plain_data,
                RowFilter::new(vec![Box::new(plain_pred)]),
                None,
                None,
                RowSelectionPolicy::Selectors,
                false
            ),
            ids_where(n, |i| a_vals[i] == Some("k2"))
        );
        assert!(calls.swap(0, Ordering::Relaxed) > 0);

        // Single-value dict with sparse offset index + mixed dict/PLAIN overflow fallback.
        let mixed_vals: Vec<Option<String>> = (0..200)
            .map(|i| {
                if i < 100 {
                    (i % 3 != 0).then(|| "sole".to_string())
                } else if i == 150 {
                    Some("sole".to_string())
                } else {
                    Some(format!("unique_rg1_overflow_value_{i:04}"))
                }
            })
            .collect();
        let mixed_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("s", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(Int32Array::from((0..200).collect::<Vec<_>>())),
                Arc::new(StringArray::from(mixed_vals.clone())),
            ],
        )
        .unwrap();
        let mixed_data = write_parquet(
            &mixed_batch,
            WriterProperties::builder()
                .set_dictionary_enabled(true)
                .set_dictionary_page_size_limit(64)
                .set_data_page_row_count_limit(50)
                .set_max_row_group_row_count(Some(100))
                .build(),
        );
        let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Required);
        let meta = ArrowReaderMetadata::load(&mixed_data, options).unwrap();
        assert!(is_all_dictionary_encoded(
            meta.metadata().row_group(0).column(1)
        ));
        assert!(!is_all_dictionary_encoded(
            meta.metadata().row_group(1).column(1)
        ));

        let mask = ProjectionMask::leaves(meta.parquet_schema(), [1]);
        let sparse_sel = RowSelection::from(vec![
            RowSelector::select(40),
            RowSelector::skip(80),
            RowSelector::select(80),
        ]);
        let expected_mixed = ids_where(200, |i| {
            !(40..120).contains(&i) && mixed_vals[i].as_deref() == Some("sole")
        });
        for use_push in [false, true] {
            let eval_calls = Arc::new(AtomicUsize::new(0));
            let eval_calls_c = Arc::clone(&eval_calls);
            let pred = ArrowPredicateFn::new(mask.clone(), move |b| {
                eval_calls_c.fetch_add(1, Ordering::Relaxed);
                Ok(b.column(0)
                    .as_string::<i32>()
                    .iter()
                    .map(|v| Some(v == Some("sole")))
                    .collect())
            })
            .with_pushdown_expr(eq_str("sole"));
            assert_eq!(
                read_ids(
                    mixed_data.clone(),
                    RowFilter::new(vec![Box::new(pred)]),
                    Some(sparse_sel.clone()),
                    None,
                    RowSelectionPolicy::Auto { threshold: 32 },
                    use_push,
                ),
                expected_mixed
            );
            assert!(eval_calls.load(Ordering::Relaxed) > 0);
        }
    }

    #[test]
    fn dict_pushdown_mask_respects_sparse_loaded_row_ranges() {
        let n = 400usize;
        let tags: Vec<&str> = (0..n).map(|i| ["a", "b", "c", "d"][i % 4]).collect();
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("tag", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(Int32Array::from((0..n as i32).collect::<Vec<_>>())),
                Arc::new(StringArray::from(tags.clone())),
            ],
        )
        .unwrap();

        let data = write_parquet(
            &batch,
            WriterProperties::builder()
                .set_dictionary_enabled(true)
                .set_data_page_row_count_limit(50)
                .set_write_batch_size(50)
                .build(),
        );
        let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Required);
        let meta = ArrowReaderMetadata::load(&data, options).unwrap();
        assert!(
            meta.metadata()
                .page_index()
                .unwrap()
                .page_locations(0, 1)
                .unwrap()
                .len()
                >= 4
        );

        // Prune leading (0..50), middle (150..250), and trailing (350..400) pages via a Mask selection.
        let prior_bits: Vec<bool> = (0..n)
            .map(|i| (50..150).contains(&i) || (250..350).contains(&i))
            .collect();
        let prior = RowSelection::from_boolean_buffer(BooleanBuffer::from(prior_bits.clone()));
        let expected = ids_where(n, |i| prior_bits[i] && tags[i] == "b");

        let proj = ProjectionMask::leaves(meta.parquet_schema(), [1]);
        for policy in [
            RowSelectionPolicy::Mask,
            RowSelectionPolicy::Selectors,
            RowSelectionPolicy::Auto { threshold: 32 },
        ] {
            let filter = RowFilter::new(vec![panic_on_eval(proj.clone(), eq_str("b"))]);
            let mut dec = ParquetPushDecoderBuilder::new_with_metadata(meta.clone())
                .with_batch_size(64)
                .with_row_selection(prior.clone())
                .with_row_filter(filter)
                .with_row_selection_policy(policy)
                .build()
                .unwrap();
            let mut out = Vec::new();
            loop {
                match dec.try_decode().unwrap() {
                    DecodeResult::NeedsData(ranges) => {
                        let bufs = ranges
                            .iter()
                            .map(|r| data.slice(r.start as usize..r.end as usize))
                            .collect();
                        dec.push_ranges(ranges, bufs).unwrap();
                    }
                    DecodeResult::Data(batch) => out.push(batch),
                    DecodeResult::Finished => break,
                }
            }
            let actual: Vec<Option<i32>> = out
                .iter()
                .flat_map(|b| b.column(0).as_primitive::<Int32Type>().iter())
                .collect();
            assert_eq!(actual, expected, "policy={policy:?}");
        }
    }

    #[test]
    fn eval_unfiltered_errors_on_truncated_column_chunk() {
        use crate::column::page::PageReader;

        struct EmptyPageReader;
        impl Iterator for EmptyPageReader {
            type Item = Result<crate::column::page::Page>;
            fn next(&mut self) -> Option<Self::Item> {
                None
            }
        }
        impl PageReader for EmptyPageReader {
            fn get_next_page(&mut self) -> Result<Option<crate::column::page::Page>> {
                Ok(None)
            }
            fn peek_next_page(&mut self) -> Result<Option<crate::column::page::PageMetadata>> {
                Ok(None)
            }
            fn skip_next_page(&mut self) -> Result<()> {
                Ok(())
            }
        }

        let col_desc = Arc::new(ColumnDescriptor::new(
            Arc::new(
                Type::primitive_type_builder("x", PhysicalType::INT32)
                    .build()
                    .unwrap(),
            ),
            0,
            0,
            ColumnPath::from("x"),
        ));
        let expr = BoundExpr::Compare {
            op: CompareOp::Eq,
            value: BoundScalar::Int32(1),
        };
        let mut col_reader = FilterColumnReader::new_with_decoders(
            col_desc.clone(),
            Box::new(EmptyPageReader),
            FilterValueDecoder::with_expr(col_desc.clone(), expr.clone()),
            None,
            None,
        );
        let mut evaluator = EncodedFilterEvaluator::new(col_desc, &expr, None);
        let err = evaluator.eval_unfiltered(&mut col_reader, 10).unwrap_err();
        assert!(err.to_string().contains("Expected to read 10 rows, read 0"));
    }
}
