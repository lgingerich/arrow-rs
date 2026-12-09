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

use crate::arrow::ProjectionMask;
use crate::arrow::array_reader::RowGroups;
use crate::arrow::arrow_reader::{CompareOp, PushdownExpr, RowSelection, RowSelector};
use crate::arrow::record_reader::definition_levels::{
    DefinitionLevelBuffer, DefinitionLevelBufferDecoder,
};
use crate::arrow::schema::{ParquetField, ParquetFieldType, parquet_to_arrow_field};
use crate::basic::{Encoding, EncodingMask, PageType, Type as PhysicalType};
use crate::column::reader::GenericColumnReader;
use crate::column::reader::decoder::{ColumnValueDecoder, RepetitionLevelDecoderImpl};
use crate::encodings::rle::{MAX_RLE_DICTIONARY_BIT_WIDTH, RleDecoder, RleRun};
use crate::errors::{ParquetError, Result};
use crate::file::metadata::ColumnChunkMetaData;
use crate::schema::types::{ColumnDescPtr, ColumnDescriptor, SchemaDescriptor};

/// Batch size used when scanning a row group without a prior [`RowSelection`].
const UNFILTERED_CHUNK_ROWS: usize = 8_192;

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
pub(crate) fn is_all_dictionary_encoded(col_meta: &ColumnChunkMetaData) -> bool {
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

/// Returns `true` if every data page in `col_meta` uses an encoding supported
/// natively by [`FilterValueDecoder`] (`RLE_DICTIONARY`, `PLAIN_DICTIONARY`, or `PLAIN`).
pub(crate) fn is_supported_for_encoded_filter(col_meta: &ColumnChunkMetaData) -> bool {
    if is_all_dictionary_encoded(col_meta) {
        return true;
    }
    if let Some(mask) = col_meta.page_encoding_stats_mask() {
        let supported = EncodingMask::new_from_encodings(
            [
                Encoding::PLAIN,
                Encoding::PLAIN_DICTIONARY,
                Encoding::RLE_DICTIONARY,
            ]
            .iter(),
        );
        let bits = mask.as_i32();
        return bits != 0 && (bits & !supported.as_i32()) == 0;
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
                    Encoding::PLAIN | Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY
                ) {
                    return false;
                }
            }
        }
        return saw_data_page;
    }
    false
}

/// Resolves the Arrow [`ArrowType`] for a top-level leaf column `leaf_idx`.
pub(crate) fn resolve_leaf_arrow_type(
    fields: Option<&ParquetField>,
    col_desc: &ColumnDescriptor,
    leaf_idx: usize,
) -> Option<ArrowType> {
    if let Some(ParquetField {
        field_type: ParquetFieldType::Group { children },
        ..
    }) = fields
    {
        for child in children {
            if let ParquetFieldType::Primitive { col_idx, .. } = child.field_type
                && col_idx == leaf_idx
            {
                return Some(child.arrow_type.clone());
            }
        }
    }
    parquet_to_arrow_field(col_desc)
        .ok()
        .map(|f| f.data_type().clone())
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
pub(crate) enum BoundScalar {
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
pub(crate) enum BoundExpr {
    Compare { op: CompareOp, value: BoundScalar },
    And(Vec<BoundExpr>),
}

impl BoundExpr {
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
}

/// Binds `expr` against `col_desc` and `arrow_type`, returning `None` if any
/// sub-expression or scalar type is not supported for encoded pushdown.
pub(crate) fn bind_pushdown_expr(
    expr: &PushdownExpr,
    col_desc: &ColumnDescriptor,
    arrow_type: &ArrowType,
) -> Option<BoundExpr> {
    match expr {
        PushdownExpr::Compare { op, value } => {
            let (arr, _) = value.get();
            Some(BoundExpr::Compare {
                op: *op,
                value: bind_scalar(arr, col_desc, arrow_type)?,
            })
        }
        PushdownExpr::And(children) => children
            .iter()
            .map(|c| bind_pushdown_expr(c, col_desc, arrow_type))
            .collect::<Option<Vec<_>>>()
            .map(BoundExpr::And),
    }
}

fn is_utf8_type(dt: &ArrowType) -> bool {
    matches!(
        dt,
        ArrowType::Utf8 | ArrowType::LargeUtf8 | ArrowType::Utf8View
    )
}

fn is_binary_type(dt: &ArrowType) -> bool {
    matches!(
        dt,
        ArrowType::Binary | ArrowType::LargeBinary | ArrowType::BinaryView
    )
}

fn bind_scalar(
    arr: &dyn Array,
    col_desc: &ColumnDescriptor,
    arrow_type: &ArrowType,
) -> Option<BoundScalar> {
    let scalar_type = arr.data_type();
    let compatible = scalar_type == arrow_type
        || (is_utf8_type(scalar_type) && is_utf8_type(arrow_type))
        || (is_binary_type(scalar_type) && is_binary_type(arrow_type));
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
        (PhysicalType::FIXED_LEN_BYTE_ARRAY, ArrowType::Float16) if col_desc.type_length() == 2 => {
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
}

fn eval_fixed_width_dict<const N: usize>(
    raw: &[u8],
    num_values: usize,
    target: [u8; N],
) -> Result<DictMatch> {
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
    Ok(DictMatch::from_matches(num_values, &matches))
}

fn eval_dict_expr(
    expr: &BoundExpr,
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

    match expr {
        BoundExpr::And(children) => {
            let mut acc = DictMatch::All;
            for child in children {
                acc = acc.and(eval_dict_expr(child, col_desc, buf, num_values, encoding)?);
                if matches!(acc, DictMatch::None) {
                    return Ok(DictMatch::None);
                }
            }
            Ok(acc)
        }
        BoundExpr::Compare {
            op: CompareOp::Eq,
            value,
        } => eval_dict_eq(value, col_desc, buf.as_ref(), num_values),
    }
}

fn eval_dict_eq(
    val: &BoundScalar,
    col_desc: &ColumnDescriptor,
    raw: &[u8],
    num_values: usize,
) -> Result<DictMatch> {
    match val {
        BoundScalar::Null => Ok(DictMatch::None),
        BoundScalar::Boolean(target) => {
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
        BoundScalar::Int32(target) => {
            eval_fixed_width_dict::<4>(raw, num_values, target.to_le_bytes())
        }
        BoundScalar::Int64(target) => {
            eval_fixed_width_dict::<8>(raw, num_values, target.to_le_bytes())
        }
        // Bitwise equality matches `arrow_ord::cmp::eq` (IEEE 754 totalOrder).
        BoundScalar::Float16(target) => {
            eval_fixed_width_dict::<2>(raw, num_values, target.to_le_bytes())
        }
        BoundScalar::Float(target) => {
            eval_fixed_width_dict::<4>(raw, num_values, target.to_le_bytes())
        }
        BoundScalar::Double(target) => {
            eval_fixed_width_dict::<8>(raw, num_values, target.to_le_bytes())
        }
        BoundScalar::ByteArray(target) => {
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
        BoundScalar::FixedLenByteArray(target) => {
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

/// [`ColumnValueDecoder`] that evaluates a [`BoundExpr`] directly on encoded
/// Parquet pages (`RLE_DICTIONARY`, `PLAIN_DICTIONARY`, and `PLAIN`) into a
/// [`BooleanBufferBuilder`] without materializing Arrow arrays.
struct FilterValueDecoder {
    col_desc: ColumnDescPtr,
    expr: BoundExpr,
    dict: Option<(DictMatch, u32)>,
    page: Option<PageFilterDecoder>,
    rle_scratch: [u32; 1024],
}

enum PageFilterDecoder {
    Const(bool),
    Dict {
        rle: Option<RleDecoder>,
        value_data: Bytes,
    },
    Plain {
        data: Bytes,
        /// Byte offset for all physical types except `BOOLEAN` (bit offset).
        offset: usize,
    },
}

impl FilterValueDecoder {
    fn with_expr(col_desc: ColumnDescPtr, expr: BoundExpr) -> Self {
        Self {
            col_desc,
            expr,
            dict: None,
            page: None,
            rle_scratch: [0u32; 1024],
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

    fn new(_col: &ColumnDescPtr) -> Self {
        unreachable!("FilterValueDecoder must be constructed via FilterValueDecoder::with_expr")
    }

    fn set_dict(
        &mut self,
        buf: Bytes,
        num_values: u32,
        encoding: Encoding,
        _is_sorted: bool,
    ) -> Result<()> {
        let dict_match = eval_dict_expr(
            &self.expr,
            self.col_desc.as_ref(),
            &buf,
            num_values as usize,
            encoding,
        )?;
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
                } else {
                    PageFilterDecoder::Dict {
                        rle: None,
                        value_data: data,
                    }
                }
            }
            Encoding::PLAIN => PageFilterDecoder::Plain { data, offset: 0 },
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
            PageFilterDecoder::Const(val) => {
                out.append_n(num_values, *val);
            }
            PageFilterDecoder::Dict { rle, value_data } => {
                let (dict_match, dict_len) = self.dict.as_ref().unwrap();
                let rle = get_or_init_rle(rle, value_data)?;
                eval_rle_into(
                    rle,
                    num_values,
                    &mut self.rle_scratch,
                    *dict_len,
                    dict_match,
                    out,
                )?;
            }
            PageFilterDecoder::Plain { data, offset } => {
                eval_plain_expr(
                    &self.expr,
                    self.col_desc.as_ref(),
                    data.as_ref(),
                    offset,
                    num_values,
                    out,
                )?;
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
            PageFilterDecoder::Const(_) => Ok(num_values),
            PageFilterDecoder::Dict { rle, value_data } => {
                let rle = get_or_init_rle(rle, value_data)?;
                let skipped = rle.skip(num_values)?;
                if skipped != num_values {
                    return Err(general_err!("Truncated dictionary indices while skipping"));
                }
                Ok(skipped)
            }
            PageFilterDecoder::Plain { data, offset } => {
                skip_plain(self.col_desc.as_ref(), data.as_ref(), offset, num_values)?;
                Ok(num_values)
            }
        }
    }
}

fn eval_plain_expr(
    expr: &BoundExpr,
    col_desc: &ColumnDescriptor,
    raw: &[u8],
    offset: &mut usize,
    num_values: usize,
    out: &mut BooleanBufferBuilder,
) -> Result<()> {
    match expr {
        BoundExpr::Compare {
            op: CompareOp::Eq,
            value,
        } => eval_plain_eq(value, col_desc, raw, offset, num_values, out),
        BoundExpr::And(children) if children.is_empty() => {
            skip_plain(col_desc, raw, offset, num_values)?;
            out.append_n(num_values, true);
            Ok(())
        }
        BoundExpr::And(children) if children.len() == 1 => {
            eval_plain_expr(&children[0], col_desc, raw, offset, num_values, out)
        }
        BoundExpr::And(children) => {
            let start_offset = *offset;
            let mut acc_builder = BooleanBufferBuilder::new(num_values);
            eval_plain_expr(
                &children[0],
                col_desc,
                raw,
                offset,
                num_values,
                &mut acc_builder,
            )?;
            let mut acc = acc_builder.finish();
            let end_offset = *offset;
            for child in &children[1..] {
                let mut child_offset = start_offset;
                let mut child_builder = BooleanBufferBuilder::new(num_values);
                eval_plain_expr(
                    child,
                    col_desc,
                    raw,
                    &mut child_offset,
                    num_values,
                    &mut child_builder,
                )?;
                acc = &acc & &child_builder.finish();
            }
            *offset = end_offset;
            out.append_buffer(&acc);
            Ok(())
        }
    }
}

fn eval_plain_fixed_width<const N: usize>(
    raw: &[u8],
    offset: &mut usize,
    num_values: usize,
    target: [u8; N],
    out: &mut BooleanBufferBuilder,
) -> Result<()> {
    let bytes_needed = num_values
        .checked_mul(N)
        .ok_or_else(|| general_err!("plain page size overflow"))?;
    let end = offset
        .checked_add(bytes_needed)
        .ok_or_else(|| general_err!("plain page offset overflow"))?;
    if end > raw.len() {
        return Err(eof_err!(
            "PLAIN page truncated: need {end} bytes, got {}",
            raw.len()
        ));
    }
    let slice = &raw[*offset..end];
    let (items, _) = slice.as_chunks::<N>();
    let (chunks, rem) = items.as_chunks::<64>();
    for chunk in chunks {
        let mut word = 0u64;
        for (i, item) in chunk.iter().enumerate() {
            word |= ((*item == target) as u64) << i;
        }
        out.append_word(word, 64);
    }
    if !rem.is_empty() {
        let mut word = 0u64;
        for (i, item) in rem.iter().enumerate() {
            word |= ((*item == target) as u64) << i;
        }
        out.append_word(word, rem.len());
    }
    *offset = end;
    Ok(())
}

fn eval_plain_eq(
    val: &BoundScalar,
    col_desc: &ColumnDescriptor,
    raw: &[u8],
    offset: &mut usize,
    num_values: usize,
    out: &mut BooleanBufferBuilder,
) -> Result<()> {
    match val {
        BoundScalar::Null => {
            skip_plain(col_desc, raw, offset, num_values)?;
            out.append_n(num_values, false);
            Ok(())
        }
        BoundScalar::Boolean(target) => {
            let end_bit = offset
                .checked_add(num_values)
                .ok_or_else(|| general_err!("plain boolean offset overflow"))?;
            let required_bytes = end_bit.div_ceil(8);
            if required_bytes > raw.len() {
                return Err(eof_err!(
                    "PLAIN boolean page truncated: need {required_bytes} bytes, got {}",
                    raw.len()
                ));
            }
            for bit in *offset..end_bit {
                let b = (raw[bit / 8] >> (bit % 8)) & 1 != 0;
                out.append(b == *target);
            }
            *offset = end_bit;
            Ok(())
        }
        BoundScalar::Int32(target) => {
            eval_plain_fixed_width::<4>(raw, offset, num_values, target.to_le_bytes(), out)
        }
        BoundScalar::Int64(target) => {
            eval_plain_fixed_width::<8>(raw, offset, num_values, target.to_le_bytes(), out)
        }
        BoundScalar::Float16(target) => {
            eval_plain_fixed_width::<2>(raw, offset, num_values, target.to_le_bytes(), out)
        }
        BoundScalar::Float(target) => {
            eval_plain_fixed_width::<4>(raw, offset, num_values, target.to_le_bytes(), out)
        }
        BoundScalar::Double(target) => {
            eval_plain_fixed_width::<8>(raw, offset, num_values, target.to_le_bytes(), out)
        }
        BoundScalar::ByteArray(target) => {
            let target = target.as_ref();
            let mut pos = *offset;
            let mut word = 0u64;
            let mut bit = 0usize;
            for i in 0..num_values {
                let len_end = pos
                    .checked_add(4)
                    .ok_or_else(|| general_err!("plain byte array offset overflow"))?;
                if len_end > raw.len() {
                    return Err(eof_err!("PLAIN byte array page truncated at value {i}"));
                }
                let len = u32::from_le_bytes(raw[pos..len_end].try_into().unwrap()) as usize;
                let data_end = len_end
                    .checked_add(len)
                    .ok_or_else(|| general_err!("plain byte array length overflow"))?;
                if data_end > raw.len() {
                    return Err(eof_err!("PLAIN byte array page truncated at value {i}"));
                }
                word |= ((&raw[len_end..data_end] == target) as u64) << bit;
                bit += 1;
                if bit == 64 {
                    out.append_word(word, 64);
                    word = 0;
                    bit = 0;
                }
                pos = data_end;
            }
            if bit > 0 {
                out.append_word(word, bit);
            }
            *offset = pos;
            Ok(())
        }
        BoundScalar::FixedLenByteArray(target) => {
            let type_len = usize::try_from(col_desc.type_length())
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    general_err!(
                        "invalid FIXED_LEN_BYTE_ARRAY type_length {}",
                        col_desc.type_length()
                    )
                })?;
            let bytes_needed = num_values
                .checked_mul(type_len)
                .ok_or_else(|| general_err!("plain FLBA size overflow"))?;
            let end = offset
                .checked_add(bytes_needed)
                .ok_or_else(|| general_err!("plain FLBA offset overflow"))?;
            if end > raw.len() {
                return Err(eof_err!(
                    "PLAIN FLBA page truncated: need {end} bytes, got {}",
                    raw.len()
                ));
            }
            let target = target.as_ref();
            let mut word = 0u64;
            let mut bit = 0usize;
            for chunk in raw[*offset..end].chunks_exact(type_len) {
                word |= ((chunk == target) as u64) << bit;
                bit += 1;
                if bit == 64 {
                    out.append_word(word, 64);
                    word = 0;
                    bit = 0;
                }
            }
            if bit > 0 {
                out.append_word(word, bit);
            }
            *offset = end;
            Ok(())
        }
    }
}

fn skip_plain(
    col_desc: &ColumnDescriptor,
    raw: &[u8],
    offset: &mut usize,
    num_values: usize,
) -> Result<()> {
    match col_desc.physical_type() {
        PhysicalType::BOOLEAN => {
            let end_bit = offset
                .checked_add(num_values)
                .ok_or_else(|| general_err!("plain boolean skip overflow"))?;
            if end_bit.div_ceil(8) > raw.len() {
                return Err(eof_err!("PLAIN boolean page truncated while skipping"));
            }
            *offset = end_bit;
            Ok(())
        }
        PhysicalType::INT32 | PhysicalType::FLOAT => {
            let end = offset
                .checked_add(
                    num_values
                        .checked_mul(4)
                        .ok_or_else(|| general_err!("overflow"))?,
                )
                .ok_or_else(|| general_err!("overflow"))?;
            if end > raw.len() {
                return Err(eof_err!("PLAIN page truncated while skipping"));
            }
            *offset = end;
            Ok(())
        }
        PhysicalType::INT64 | PhysicalType::DOUBLE => {
            let end = offset
                .checked_add(
                    num_values
                        .checked_mul(8)
                        .ok_or_else(|| general_err!("overflow"))?,
                )
                .ok_or_else(|| general_err!("overflow"))?;
            if end > raw.len() {
                return Err(eof_err!("PLAIN page truncated while skipping"));
            }
            *offset = end;
            Ok(())
        }
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            let type_len = usize::try_from(col_desc.type_length())
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    general_err!(
                        "invalid FIXED_LEN_BYTE_ARRAY type_length {}",
                        col_desc.type_length()
                    )
                })?;
            let end = offset
                .checked_add(
                    num_values
                        .checked_mul(type_len)
                        .ok_or_else(|| general_err!("overflow"))?,
                )
                .ok_or_else(|| general_err!("overflow"))?;
            if end > raw.len() {
                return Err(eof_err!("PLAIN FLBA page truncated while skipping"));
            }
            *offset = end;
            Ok(())
        }
        PhysicalType::BYTE_ARRAY => {
            let mut pos = *offset;
            for i in 0..num_values {
                let len_end = pos
                    .checked_add(4)
                    .ok_or_else(|| general_err!("plain byte array skip overflow"))?;
                if len_end > raw.len() {
                    return Err(eof_err!("PLAIN byte array truncated while skipping {i}"));
                }
                let len = u32::from_le_bytes(raw[pos..len_end].try_into().unwrap()) as usize;
                let data_end = len_end
                    .checked_add(len)
                    .ok_or_else(|| general_err!("plain byte array skip length overflow"))?;
                if data_end > raw.len() {
                    return Err(eof_err!("PLAIN byte array truncated while skipping {i}"));
                }
                pos = data_end;
            }
            *offset = pos;
            Ok(())
        }
        PhysicalType::INT96 => Err(nyi_err!("Unsupported physical type INT96 for PLAIN skip")),
    }
}

/// Evaluates `expr` directly on encoded pages for `leaf_idx` using
/// [`GenericColumnReader`] and [`FilterValueDecoder`].
pub(crate) fn evaluate_encoded_predicate(
    row_groups: &dyn RowGroups,
    leaf_idx: usize,
    expr: &BoundExpr,
    prior_selection: Option<&RowSelection>,
    limit: Option<usize>,
) -> Result<(Vec<BooleanArray>, usize)> {
    let col_desc = row_groups
        .metadata()
        .file_metadata()
        .schema_descr()
        .column(leaf_idx);
    let max_def_level = col_desc.max_def_level();
    let null_matches = expr.eval_null().is_true();

    let mut remaining_selection = prior_selection.cloned();
    let mut filters: Vec<BooleanArray> = Vec::new();
    let mut processed_rows: usize = 0;
    let mut matched_rows: usize = 0;

    let mut def_buf =
        (max_def_level > 0).then(|| DefinitionLevelBuffer::new(&col_desc, max_def_level == 1));
    let mut non_null_out = BooleanBufferBuilder::new(0);

    let rg_metas: Vec<_> = row_groups.row_groups().collect();
    for (rg_meta, page_reader_res) in rg_metas
        .into_iter()
        .zip(row_groups.column_chunks(leaf_idx)?)
    {
        if limit.is_some_and(|lim| matched_rows >= lim)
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

        let page_reader = page_reader_res?;
        let def_decoder = (max_def_level > 0)
            .then(|| DefinitionLevelBufferDecoder::new(max_def_level, max_def_level == 1));
        let mut col_reader = GenericColumnReader::<
            RepetitionLevelDecoderImpl,
            DefinitionLevelBufferDecoder,
            FilterValueDecoder,
        >::new_with_decoders(
            col_desc.clone(),
            page_reader,
            FilterValueDecoder::with_expr(col_desc.clone(), expr.clone()),
            def_decoder,
            None,
        );

        // O(1) whole-row-group skip when every page in this chunk is dictionary-encoded
        // and the dictionary match is constant (None or All).
        if is_all_dictionary_encoded(rg_meta.column(leaf_idx)) {
            col_reader.read_dictionary_if_next()?;
            if let Some(const_val) = col_reader
                .values_decoder()
                .const_dict_chunk_result(null_matches)
            {
                let selected = rg_sel.as_ref().map(|s| s.row_count()).unwrap_or(rg_rows);
                if selected > 0 {
                    let buf = if const_val {
                        BooleanBuffer::new_set(selected)
                    } else {
                        BooleanBuffer::new_unset(selected)
                    };
                    if push_filter(
                        BooleanArray::new(buf, None),
                        limit,
                        &mut processed_rows,
                        &mut matched_rows,
                        &mut filters,
                    ) {
                        break;
                    }
                }
                continue;
            }
        }

        match rg_sel {
            None => {
                let mut remaining = rg_rows;
                while remaining > 0 {
                    let chunk = remaining.min(UNFILTERED_CHUNK_ROWS);
                    let mut out = BooleanBufferBuilder::new(chunk);
                    let read = read_selected_rows(
                        &mut col_reader,
                        chunk,
                        def_buf.as_mut(),
                        &mut non_null_out,
                        null_matches,
                        &mut out,
                    )?;
                    if read == 0 {
                        break;
                    }
                    remaining -= read;
                    if push_filter(
                        BooleanArray::new(out.finish(), None),
                        limit,
                        &mut processed_rows,
                        &mut matched_rows,
                        &mut filters,
                    ) {
                        return Ok((filters, processed_rows));
                    }
                }
            }
            Some(sel) => {
                let selected_rows = sel.row_count();
                let mut out = BooleanBufferBuilder::new(selected_rows);
                if let Some(mask) = sel.as_mask() {
                    let mut chunk_out = BooleanBufferBuilder::new(UNFILTERED_CHUNK_ROWS);
                    let mut pos = 0usize;
                    while pos < mask.len() && out.len() < selected_rows {
                        let chunk_len = (mask.len() - pos).min(UNFILTERED_CHUNK_ROWS);
                        let chunk_mask = mask.slice(pos, chunk_len);
                        let set_bits = chunk_mask.count_set_bits();
                        if set_bits == 0 {
                            let skipped = col_reader.skip_records(chunk_len)?;
                            if skipped != chunk_len {
                                return Err(general_err!(
                                    "Expected to skip {chunk_len} rows, skipped {skipped}"
                                ));
                            }
                        } else {
                            chunk_out.truncate(0);
                            let read = read_selected_rows(
                                &mut col_reader,
                                chunk_len,
                                def_buf.as_mut(),
                                &mut non_null_out,
                                null_matches,
                                &mut chunk_out,
                            )?;
                            if read != chunk_len {
                                return Err(general_err!(
                                    "Expected to read {chunk_len} rows, read {read}"
                                ));
                            }
                            let chunk_slice = chunk_out.as_slice();
                            if set_bits == chunk_len {
                                out.append_packed_range(0..chunk_len, chunk_slice);
                            } else {
                                for (start, end) in chunk_mask.set_slices() {
                                    out.append_packed_range(start..end, chunk_slice);
                                }
                            }
                        }
                        pos += chunk_len;
                    }
                } else {
                    for &selector in sel.iter() {
                        if out.len() == selected_rows {
                            break;
                        }
                        apply_selector(
                            selector,
                            &mut col_reader,
                            def_buf.as_mut(),
                            &mut non_null_out,
                            null_matches,
                            &mut out,
                        )?;
                    }
                }
                if push_filter(
                    BooleanArray::new(out.finish(), None),
                    limit,
                    &mut processed_rows,
                    &mut matched_rows,
                    &mut filters,
                ) {
                    break;
                }
            }
        }
    }

    Ok((filters, processed_rows))
}

fn apply_selector(
    selector: RowSelector,
    col_reader: &mut GenericColumnReader<
        RepetitionLevelDecoderImpl,
        DefinitionLevelBufferDecoder,
        FilterValueDecoder,
    >,
    def_buf: Option<&mut DefinitionLevelBuffer>,
    non_null_out: &mut BooleanBufferBuilder,
    null_matches: bool,
    out: &mut BooleanBufferBuilder,
) -> Result<()> {
    if selector.row_count == 0 {
        return Ok(());
    }
    if selector.skip {
        let skipped = col_reader.skip_records(selector.row_count)?;
        if skipped != selector.row_count {
            return Err(general_err!(
                "Expected to skip {} rows, skipped {skipped}",
                selector.row_count
            ));
        }
        return Ok(());
    }
    let read = read_selected_rows(
        col_reader,
        selector.row_count,
        def_buf,
        non_null_out,
        null_matches,
        out,
    )?;
    if read != selector.row_count {
        return Err(general_err!(
            "Expected to read {} rows, read {read}",
            selector.row_count
        ));
    }
    Ok(())
}

fn read_selected_rows(
    col_reader: &mut GenericColumnReader<
        RepetitionLevelDecoderImpl,
        DefinitionLevelBufferDecoder,
        FilterValueDecoder,
    >,
    row_count: usize,
    def_buf: Option<&mut DefinitionLevelBuffer>,
    non_null_out: &mut BooleanBufferBuilder,
    null_matches: bool,
    out: &mut BooleanBufferBuilder,
) -> Result<usize> {
    match def_buf {
        None => {
            let (records, _, _) = col_reader.read_records(row_count, None, None, out)?;
            Ok(records)
        }
        Some(def_buf) => {
            non_null_out.truncate(0);
            let (records, non_nulls, _) =
                col_reader.read_records(row_count, Some(def_buf), None, non_null_out)?;
            let bitmask = def_buf.consume_bitmask();
            let _ = def_buf.consume_levels();
            if records == 0 {
                return Ok(0);
            }
            if non_nulls == 0 {
                out.append_n(records, null_matches);
                return Ok(records);
            }
            if non_nulls == records || bitmask.is_none() {
                out.append_packed_range(0..records, non_null_out.as_slice());
                return Ok(records);
            }
            let valid = BooleanBuffer::new(bitmask.unwrap(), 0, records);
            let non_null_slice = non_null_out.as_slice();
            let mut prev_end = 0usize;
            let mut value_idx = 0usize;
            for (start, end) in valid.set_slices() {
                if start > prev_end {
                    out.append_n(start - prev_end, null_matches);
                }
                let run_len = end - start;
                out.append_packed_range(value_idx..value_idx + run_len, non_null_slice);
                value_idx += run_len;
                prev_end = end;
            }
            if prev_end < records {
                out.append_n(records - prev_end, null_matches);
            }
            Ok(records)
        }
    }
}

fn push_filter(
    filter: BooleanArray,
    limit: Option<usize>,
    processed_rows: &mut usize,
    matched_rows: &mut usize,
    filters: &mut Vec<BooleanArray>,
) -> bool {
    *processed_rows += filter.len();
    match limit {
        Some(lim) if lim - *matched_rows <= filter.len() => {
            let truncated = filter.take_n_true(lim - *matched_rows);
            *matched_rows += truncated.true_count();
            filters.push(truncated);
            *matched_rows >= lim
        }
        _ => {
            *matched_rows += filter.true_count();
            filters.push(filter);
            false
        }
    }
}

fn get_or_init_rle<'a>(
    slot: &'a mut Option<RleDecoder>,
    value_data: &Bytes,
) -> Result<&'a mut RleDecoder> {
    if slot.is_none() {
        let bit_width = *value_data
            .first()
            .ok_or_else(|| general_err!("dictionary index page is empty"))?;
        if bit_width > MAX_RLE_DICTIONARY_BIT_WIDTH {
            return Err(general_err!(
                "Invalid or corrupted RLE bit width {bit_width}. Max allowed is {MAX_RLE_DICTIONARY_BIT_WIDTH}"
            ));
        }
        let mut dec = RleDecoder::new(bit_width);
        dec.set_data(value_data.slice(1..))?;
        *slot = Some(dec);
    }
    Ok(slot.as_mut().unwrap())
}

fn pack_matches(indices: &[u32], out: &mut BooleanBufferBuilder, mut f: impl FnMut(u32) -> bool) {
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

fn eval_rle_into(
    rle: &mut RleDecoder,
    count: usize,
    scratch: &mut [u32; 1024],
    dict_len: u32,
    dict_match: &DictMatch,
    out: &mut BooleanBufferBuilder,
) -> Result<()> {
    let visited = rle.visit_runs(count, scratch, |run| match run {
        RleRun::Rle(idx, run_len) => {
            if idx >= dict_len {
                return Err(general_err!(
                    "Dictionary index {idx} out of bounds for dictionary of length {dict_len}"
                ));
            }
            out.append_n(run_len, dict_match.matches(idx));
            Ok(())
        }
        RleRun::Packed(indices) => {
            let max_idx = indices.iter().copied().fold(0u32, u32::max);
            if max_idx >= dict_len {
                return Err(general_err!(
                    "Dictionary index {max_idx} out of bounds for dictionary of length {dict_len}"
                ));
            }
            match dict_match {
                DictMatch::None => out.append_n(indices.len(), false),
                DictMatch::All => out.append_n(indices.len(), true),
                DictMatch::Single(target) => pack_matches(indices, out, |idx| idx == *target),
                DictMatch::Bitmap(bits) => {
                    pack_matches(indices, out, |idx| bits.value(idx as usize))
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DecodeResult;
    use crate::arrow::ArrowWriter;
    use crate::arrow::arrow_reader::{
        ArrowPredicate, ArrowPredicateFn, ParquetRecordBatchReaderBuilder, RowFilter,
        RowSelectionPolicy,
    };
    use crate::arrow::push_decoder::ParquetPushDecoderBuilder;
    use crate::file::properties::{WriterProperties, WriterVersion};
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
            let meta =
                crate::arrow::arrow_reader::ArrowReaderMetadata::load(&data, Default::default())
                    .unwrap();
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

    fn eq_str(s: &str) -> PushdownExpr {
        PushdownExpr::eq(Scalar::new(Arc::new(StringArray::from(vec![s])) as ArrayRef))
    }

    fn eq_i32(v: i32) -> PushdownExpr {
        PushdownExpr::eq(Scalar::new(Arc::new(Int32Array::from(vec![v])) as ArrayRef))
    }

    fn eq_i64(v: i64) -> PushdownExpr {
        PushdownExpr::eq(Scalar::new(Arc::new(Int64Array::from(vec![v])) as ArrayRef))
    }

    fn panic_on_eval(projection: ProjectionMask, expr: PushdownExpr) -> Box<dyn ArrowPredicate> {
        Box::new(
            ArrowPredicateFn::new(projection, |_| {
                panic!("ArrowPredicate::evaluate should not be called for encoded pushdown")
            })
            .with_pushdown_expr(expr),
        )
    }

    #[test]
    fn dict_pushdown_bypasses_evaluate_sync_and_push() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let tags: Vec<Option<&str>> = (0..500)
            .map(|i| {
                [
                    None,
                    Some("alpha"),
                    Some("beta"),
                    Some("gamma"),
                    Some("delta"),
                ][i % 5]
            })
            .collect();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..500).collect::<Vec<_>>())) as ArrayRef,
                Arc::new(StringArray::from(tags)) as ArrayRef,
            ],
        )
        .unwrap();

        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let props = WriterProperties::builder()
                .set_writer_version(version)
                .set_dictionary_enabled(true)
                .set_max_row_group_row_count(Some(200))
                .build();
            let data = write_parquet(&batch, props);
            let meta = ParquetRecordBatchReaderBuilder::try_new(data.clone())
                .unwrap()
                .metadata()
                .clone();
            let mask = ProjectionMask::leaves(meta.file_metadata().schema_descr(), [1]);

            for (needle, expected) in [
                (
                    "beta",
                    (0..500)
                        .filter(|i| i % 5 == 2)
                        .map(Some)
                        .collect::<Vec<_>>(),
                ),
                ("not_present", vec![]),
            ] {
                let expr = eq_str(needle);
                for policy in [RowSelectionPolicy::Selectors, RowSelectionPolicy::Mask] {
                    for use_push in [false, true] {
                        assert_eq!(
                            read_ids(
                                data.clone(),
                                RowFilter::new(vec![panic_on_eval(mask.clone(), expr.clone())]),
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
    fn dict_pushdown_all_physical_types_and_float_total_order() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("c_i32", DataType::Int32, true),
            Field::new("c_i64", DataType::Int64, true),
            Field::new("c_f32", DataType::Float32, true),
            Field::new("c_f64", DataType::Float64, true),
            Field::new("c_flba", DataType::FixedSizeBinary(4), true),
            Field::new("c_f16", DataType::Float16, true),
        ]));
        let n = 300usize;
        let c_i32: Vec<_> = (0..n)
            .map(|i| (i % 7 != 0).then_some((i % 4) as i32 * 10))
            .collect();
        let c_i64: Vec<_> = (0..n)
            .map(|i| (i % 6 != 0).then_some((i % 3) as i64 * 1000))
            .collect();
        let c_f32: Vec<_> = (0..n)
            .map(|i| {
                [
                    None,
                    Some(-0.0_f32),
                    Some(0.0_f32),
                    Some(f32::NAN),
                    Some(1.5),
                ][i % 5]
            })
            .collect();
        let c_f64: Vec<_> = (0..n)
            .map(|i| {
                [
                    None,
                    Some(-0.0_f64),
                    Some(0.0_f64),
                    Some(f64::NAN),
                    Some(2.5),
                ][i % 5]
            })
            .collect();
        let flba_vals: Vec<_> = (0..n)
            .map(|i| [None, Some(*b"aaaa"), Some(*b"bbbb")][i % 3])
            .collect();
        let c_flba = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            flba_vals.iter().map(|v| v.as_ref().map(|a| a.as_slice())),
            4,
        )
        .unwrap();
        let c_f16: Vec<_> = (0..n)
            .map(|i| {
                [
                    None,
                    Some(f16::NEG_ZERO),
                    Some(f16::ZERO),
                    Some(f16::NAN),
                    Some(f16::from_f32(1.5)),
                ][i % 5]
            })
            .collect();

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..n as i32).collect::<Vec<_>>())),
                Arc::new(Int32Array::from(c_i32.clone())),
                Arc::new(Int64Array::from(c_i64.clone())),
                Arc::new(Float32Array::from(c_f32.clone())),
                Arc::new(Float64Array::from(c_f64.clone())),
                Arc::new(c_flba),
                Arc::new(Float16Array::from(c_f16.clone())),
            ],
        )
        .unwrap();

        for dict_enabled in [true, false] {
            let data = write_parquet(
                &batch,
                WriterProperties::builder()
                    .set_dictionary_enabled(dict_enabled)
                    .build(),
            );
            let meta = ParquetRecordBatchReaderBuilder::try_new(data.clone())
                .unwrap()
                .metadata()
                .clone();
            let ps = meta.file_metadata().schema_descr();

            let cases: Vec<(usize, PushdownExpr, Vec<Option<i32>>)> = vec![
                (
                    1,
                    eq_i32(20),
                    c_i32
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| (*v == Some(20)).then_some(Some(i as i32)))
                        .collect(),
                ),
                (
                    1,
                    PushdownExpr::eq(Scalar::new(new_null_array(&DataType::Int32, 1))),
                    vec![],
                ),
                (
                    2,
                    eq_i64(2000),
                    c_i64
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| (*v == Some(2000)).then_some(Some(i as i32)))
                        .collect(),
                ),
                (
                    3,
                    PushdownExpr::eq(Scalar::new(
                        Arc::new(Float32Array::from(vec![0.0_f32])) as ArrayRef
                    )),
                    c_f32
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| {
                            v.is_some_and(|x| x.to_bits() == 0.0_f32.to_bits())
                                .then_some(Some(i as i32))
                        })
                        .collect(),
                ),
                (
                    3,
                    PushdownExpr::eq(Scalar::new(
                        Arc::new(Float32Array::from(vec![f32::NAN])) as ArrayRef
                    )),
                    c_f32
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| {
                            v.is_some_and(|x| x.to_bits() == f32::NAN.to_bits())
                                .then_some(Some(i as i32))
                        })
                        .collect(),
                ),
                (
                    4,
                    PushdownExpr::eq(Scalar::new(
                        Arc::new(Float64Array::from(vec![-0.0_f64])) as ArrayRef
                    )),
                    c_f64
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| {
                            v.is_some_and(|x| x.to_bits() == (-0.0_f64).to_bits())
                                .then_some(Some(i as i32))
                        })
                        .collect(),
                ),
                (
                    5,
                    PushdownExpr::eq(Scalar::new(Arc::new(
                        FixedSizeBinaryArray::try_from_iter([b"bbbb".as_slice()].into_iter())
                            .unwrap(),
                    ) as ArrayRef)),
                    flba_vals
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| (*v == Some(*b"bbbb")).then_some(Some(i as i32)))
                        .collect(),
                ),
                (
                    6,
                    PushdownExpr::eq(Scalar::new(
                        Arc::new(Float16Array::from(vec![f16::ZERO])) as ArrayRef
                    )),
                    c_f16
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| {
                            v.is_some_and(|x| x.to_bits() == f16::ZERO.to_bits())
                                .then_some(Some(i as i32))
                        })
                        .collect(),
                ),
                (
                    6,
                    PushdownExpr::eq(Scalar::new(
                        Arc::new(Float16Array::from(vec![f16::NAN])) as ArrayRef
                    )),
                    c_f16
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| {
                            v.is_some_and(|x| x.to_bits() == f16::NAN.to_bits())
                                .then_some(Some(i as i32))
                        })
                        .collect(),
                ),
            ];

            for (col, expr, expected) in cases {
                assert_eq!(
                    read_ids(
                        data.clone(),
                        RowFilter::new(vec![panic_on_eval(
                            ProjectionMask::leaves(ps, [col]),
                            expr
                        )]),
                        None,
                        None,
                        RowSelectionPolicy::Selectors,
                        false,
                    ),
                    expected,
                    "dict_enabled={dict_enabled}, col={col}"
                );
            }
        }
    }

    #[test]
    fn dict_pushdown_and_selection_limit_and_demotion() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let n = 400usize;
        let a_vals: Vec<_> = (0..n)
            .map(|i| [None, Some("k1"), Some("k2"), Some("k3")][i % 4])
            .collect();
        let b_vals: Vec<_> = (0..n)
            .map(|i| (i % 3 != 0).then_some((i % 2) as i32))
            .collect();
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
        let meta = ParquetRecordBatchReaderBuilder::try_new(data.clone())
            .unwrap()
            .metadata()
            .clone();
        let ps = meta.file_metadata().schema_descr();
        let mask_a = ProjectionMask::leaves(ps, [1]);
        let mask_b = ProjectionMask::leaves(ps, [2]);

        let prior = RowSelection::from(vec![
            RowSelector::skip(40),
            RowSelector::select(160),
            RowSelector::skip(80),
            RowSelector::select(120),
        ]);
        let expected: Vec<_> = (0..n)
            .filter(|&i| (40..200).contains(&i) || (280..400).contains(&i))
            .filter(|&i| a_vals[i] == Some("k2") && b_vals[i] == Some(1))
            .take(15)
            .map(|i| Some(i as i32))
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
                    use_push,
                ),
                expected
            );
        }

        // Same-column fused contradictory AND => empty; empty And => all rows including nulls.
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

        // Scalar type mismatch cleanly demotes to ArrowPredicate::evaluate.
        let mismatch_calls = Arc::new(AtomicUsize::new(0));
        let mismatch_calls_clone = Arc::clone(&mismatch_calls);
        let mismatch_pred = ArrowPredicateFn::new(mask_b, move |batch| {
            mismatch_calls_clone.fetch_add(1, Ordering::Relaxed);
            let col = batch.column(0).as_primitive::<Int32Type>();
            Ok(col.iter().map(|v| Some(v == Some(1))).collect())
        })
        .with_pushdown_expr(eq_i64(1));
        let expected_b1: Vec<_> = b_vals
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (*v == Some(1)).then_some(Some(i as i32)))
            .collect();
        assert_eq!(
            read_ids(
                data,
                RowFilter::new(vec![Box::new(mismatch_pred)]),
                None,
                None,
                RowSelectionPolicy::Selectors,
                false,
            ),
            expected_b1
        );
        assert!(mismatch_calls.load(Ordering::Relaxed) > 0);

        // Unsupported encoding (DELTA_BYTE_ARRAY) cleanly falls back to ArrowPredicate::evaluate.
        let delta_data = write_parquet(
            &batch,
            WriterProperties::builder()
                .set_dictionary_enabled(false)
                .set_column_encoding(
                    crate::schema::types::ColumnPath::from("a"),
                    Encoding::DELTA_BYTE_ARRAY,
                )
                .build(),
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = Arc::clone(&calls);
        let pred = ArrowPredicateFn::new(mask_a, move |batch| {
            calls_clone.fetch_add(1, Ordering::Relaxed);
            let col = batch.column(0).as_string::<i32>();
            Ok(col.iter().map(|v| Some(v == Some("k2"))).collect())
        })
        .with_pushdown_expr(eq_str("k2"));
        let expected_k2: Vec<_> = a_vals
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (*v == Some("k2")).then_some(Some(i as i32)))
            .collect();
        assert_eq!(
            read_ids(
                delta_data,
                RowFilter::new(vec![Box::new(pred)]),
                None,
                None,
                RowSelectionPolicy::Selectors,
                false,
            ),
            expected_k2
        );
        assert!(calls.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn dict_pushdown_handles_all_null_v1_v2_pages_and_zero_len_flba() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("s", DataType::Utf8, true),
        ]));
        let mut s_vals: Vec<Option<&str>> = Vec::with_capacity(400);
        for i in 0..200 {
            s_vals.push(Some(if i % 2 == 0 { "hit" } else { "miss" }));
        }
        s_vals.extend(std::iter::repeat_n(None, 200));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..400).collect::<Vec<_>>())),
                Arc::new(StringArray::from(s_vals)),
            ],
        )
        .unwrap();

        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let props = WriterProperties::builder()
                .set_writer_version(version)
                .set_dictionary_enabled(true)
                .set_data_page_row_count_limit(200)
                .build();
            let data = write_parquet(&batch, props);
            let meta = ParquetRecordBatchReaderBuilder::try_new(data.clone())
                .unwrap()
                .metadata()
                .clone();
            let mask = ProjectionMask::leaves(meta.file_metadata().schema_descr(), [1]);
            let expected: Vec<_> = (0..200).filter(|i| i % 2 == 0).map(Some).collect();
            assert_eq!(
                read_ids(
                    data,
                    RowFilter::new(vec![panic_on_eval(mask, eq_str("hit"))]),
                    None,
                    None,
                    RowSelectionPolicy::Selectors,
                    false,
                ),
                expected
            );
        }

        let flba0_type = Arc::new(
            crate::schema::types::Type::primitive_type_builder(
                "z",
                PhysicalType::FIXED_LEN_BYTE_ARRAY,
            )
            .with_length(0)
            .build()
            .unwrap(),
        );
        let flba0_desc = ColumnDescriptor::new(
            flba0_type,
            0,
            0,
            crate::schema::types::ColumnPath::new(vec!["z".to_string()]),
        );
        let z_scalar = Scalar::new(Arc::new(
            FixedSizeBinaryArray::try_from_iter([&[][..]].into_iter()).unwrap(),
        ) as ArrayRef);
        assert!(
            bind_pushdown_expr(
                &PushdownExpr::eq(z_scalar),
                &flba0_desc,
                &DataType::FixedSizeBinary(0)
            )
            .is_none()
        );
        assert!(
            eval_dict_eq(
                &BoundScalar::FixedLenByteArray(Bytes::new()),
                &flba0_desc,
                &[],
                1
            )
            .is_err()
        );
    }

    #[test]
    fn dict_pushdown_single_value_dict_and_sparse_offset_index() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("only", DataType::Utf8, true),
        ]));
        let n = 400usize;
        let only_vals: Vec<Option<&str>> = (0..n)
            .map(|i| if i % 3 == 0 { None } else { Some("sole") })
            .collect();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..n as i32).collect::<Vec<_>>())),
                Arc::new(StringArray::from(only_vals.clone())),
            ],
        )
        .unwrap();

        let props = WriterProperties::builder()
            .set_dictionary_enabled(true)
            .set_data_page_row_count_limit(50)
            .build();
        let data = write_parquet(&batch, props);

        let options = crate::arrow::arrow_reader::ArrowReaderOptions::new()
            .with_page_index_policy(crate::file::metadata::PageIndexPolicy::Required);
        let meta = crate::arrow::arrow_reader::ArrowReaderMetadata::load(&data, options).unwrap();
        let mask = ProjectionMask::leaves(meta.parquet_schema(), [1]);

        let prior = RowSelection::from(vec![
            RowSelector::select(40),
            RowSelector::skip(260),
            RowSelector::select(100),
        ]);
        let expected: Vec<_> = (0..n)
            .filter(|&i| !(40..300).contains(&i))
            .filter(|&i| only_vals[i] == Some("sole"))
            .map(|i| Some(i as i32))
            .collect();

        let mut dec = ParquetPushDecoderBuilder::new_with_metadata(meta)
            .with_batch_size(64)
            .with_row_selection(prior)
            .with_row_filter(RowFilter::new(vec![panic_on_eval(mask, eq_str("sole"))]))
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
                DecodeResult::Data(b) => out.push(b),
                DecodeResult::Finished => break,
            }
        }
        let actual: Vec<_> = out
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Int32Type>().iter())
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn dict_pushdown_logical_types_and_fragmented_nullable_mask() {
        let n = 200usize;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("i8", DataType::Int8, true),
            Field::new("u32", DataType::UInt32, true),
            Field::new("d32", DataType::Date32, true),
            Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
            Field::new("sv", DataType::Utf8View, true),
        ]));
        let i8_vals: Vec<_> = (0..n)
            .map(|i| [None, Some(-1i8), Some(127i8)][i % 3])
            .collect();
        let u32_vals: Vec<_> = (0..n)
            .map(|i| [None, Some(0u32), Some(u32::MAX)][i % 3])
            .collect();
        let d32_vals: Vec<_> = (0..n)
            .map(|i| [None, Some(100), Some(200)][i % 3])
            .collect();
        let ts_vals: Vec<_> = (0..n)
            .map(|i| [None, Some(1_000_000i64), Some(2_000_000i64)][i % 3])
            .collect();
        let sv_vals: Vec<_> = (0..n)
            .map(|i| [None, Some("hit"), Some("miss")][i % 3])
            .collect();

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..n as i32).collect::<Vec<_>>())),
                Arc::new(Int8Array::from(i8_vals.clone())),
                Arc::new(UInt32Array::from(u32_vals.clone())),
                Arc::new(Date32Array::from(d32_vals.clone())),
                Arc::new(TimestampMicrosecondArray::from(ts_vals.clone())),
                Arc::new(StringViewArray::from(sv_vals.clone())),
            ],
        )
        .unwrap();
        let data = write_parquet(
            &batch,
            WriterProperties::builder()
                .set_dictionary_enabled(true)
                .build(),
        );
        let meta = ParquetRecordBatchReaderBuilder::try_new(data.clone())
            .unwrap()
            .metadata()
            .clone();
        let ps = meta.file_metadata().schema_descr();

        let prior =
            RowSelection::from_boolean_buffer(BooleanBuffer::collect_bool(n, |i| i % 2 == 0));

        let cases: Vec<(usize, PushdownExpr, Vec<Option<i32>>)> = vec![
            (
                1,
                PushdownExpr::eq(Scalar::new(
                    Arc::new(Int8Array::from(vec![-1i8])) as ArrayRef
                )),
                (0..n)
                    .filter(|&i| i % 2 == 0 && i8_vals[i] == Some(-1))
                    .map(|i| Some(i as i32))
                    .collect(),
            ),
            (
                2,
                PushdownExpr::eq(Scalar::new(
                    Arc::new(UInt32Array::from(vec![u32::MAX])) as ArrayRef
                )),
                (0..n)
                    .filter(|&i| i % 2 == 0 && u32_vals[i] == Some(u32::MAX))
                    .map(|i| Some(i as i32))
                    .collect(),
            ),
            (
                3,
                PushdownExpr::eq(Scalar::new(
                    Arc::new(Date32Array::from(vec![200])) as ArrayRef
                )),
                (0..n)
                    .filter(|&i| i % 2 == 0 && d32_vals[i] == Some(200))
                    .map(|i| Some(i as i32))
                    .collect(),
            ),
            (
                4,
                PushdownExpr::eq(Scalar::new(Arc::new(TimestampMicrosecondArray::from(vec![
                    2_000_000i64,
                ])) as ArrayRef)),
                (0..n)
                    .filter(|&i| i % 2 == 0 && ts_vals[i] == Some(2_000_000))
                    .map(|i| Some(i as i32))
                    .collect(),
            ),
            (
                5,
                PushdownExpr::eq(Scalar::new(
                    Arc::new(StringViewArray::from(vec!["hit"])) as ArrayRef
                )),
                (0..n)
                    .filter(|&i| i % 2 == 0 && sv_vals[i] == Some("hit"))
                    .map(|i| Some(i as i32))
                    .collect(),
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
                expected
            );
        }
    }

    #[test]
    fn dict_pushdown_mixed_dict_and_plain_overflow_natively() {
        // RG 0 is dictionary-encoded, RG 1 overflows mid-chunk to PLAIN.
        // FilterValueDecoder evaluates BOTH natively without calling ArrowPredicate::evaluate!
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("s", DataType::Utf8, true),
        ]));
        let mut s_vals = Vec::with_capacity(200);
        for i in 0..100 {
            s_vals.push(Some(if i % 4 == 0 {
                "target".to_string()
            } else {
                "other".to_string()
            }));
        }
        for i in 100..200 {
            s_vals.push(Some(if i == 150 {
                "target".to_string()
            } else {
                format!("unique_rg1_overflow_value_{i:04}")
            }));
        }
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..200).collect::<Vec<_>>())),
                Arc::new(StringArray::from(s_vals.clone())),
            ],
        )
        .unwrap();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(true)
            .set_dictionary_page_size_limit(64)
            .set_max_row_group_row_count(Some(100))
            .build();
        let data = write_parquet(&batch, props);
        let meta = ParquetRecordBatchReaderBuilder::try_new(data.clone())
            .unwrap()
            .metadata()
            .clone();
        assert!(is_all_dictionary_encoded(meta.row_group(0).column(1)));
        assert!(!is_all_dictionary_encoded(meta.row_group(1).column(1)));
        assert!(is_supported_for_encoded_filter(meta.row_group(1).column(1)));

        let mask = ProjectionMask::leaves(meta.file_metadata().schema_descr(), [1]);
        let expected: Vec<_> = s_vals
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (v.as_deref() == Some("target")).then_some(Some(i as i32)))
            .collect();

        for use_push in [false, true] {
            assert_eq!(
                read_ids(
                    data.clone(),
                    RowFilter::new(vec![panic_on_eval(mask.clone(), eq_str("target"))]),
                    None,
                    None,
                    RowSelectionPolicy::Auto { threshold: 32 },
                    use_push,
                ),
                expected
            );
        }
    }
}
