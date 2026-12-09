// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Evaluation of [`PushdownExpr`] directly on dictionary-encoded Parquet pages.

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
use crate::arrow::arrow_reader::{CompareOp, MaskRunIter, PushdownExpr, RowSelection, RowSelector};
use crate::arrow::record_reader::definition_levels::{
    DefinitionLevelBuffer, DefinitionLevelBufferDecoder,
};
use crate::arrow::schema::{ParquetField, ParquetFieldType, parquet_to_arrow_field};
use crate::basic::{Encoding, PageType, Type as PhysicalType};
use crate::column::page::{Page, PageReader};
use crate::column::reader::decoder::{ColumnLevelDecoder, DefinitionLevelDecoder};
use crate::column::reader::parse_v1_level;
use crate::encodings::rle::{MAX_RLE_DICTIONARY_BIT_WIDTH, RleDecoder, RleRun};
use crate::errors::{ParquetError, Result};
use crate::file::metadata::ColumnChunkMetaData;
use crate::schema::types::{ColumnDescPtr, ColumnDescriptor, SchemaDescriptor};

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
/// sub-expression or scalar type is not supported for encoded pushdown (so the
/// caller cleanly falls back to `ArrowPredicate::evaluate`).
pub(crate) fn bind_pushdown_expr(
    expr: &PushdownExpr,
    col_desc: &ColumnDescriptor,
    arrow_type: &ArrowType,
) -> Option<BoundExpr> {
    match expr {
        PushdownExpr::Compare { op, value } => {
            let (arr, _) = value.get();
            let bound = bind_scalar(arr, col_desc, arrow_type)?;
            Some(BoundExpr::Compare {
                op: *op,
                value: bound,
            })
        }
        PushdownExpr::And(children) => {
            let bound: Option<Vec<BoundExpr>> = children
                .iter()
                .map(|c| bind_pushdown_expr(c, col_desc, arrow_type))
                .collect();
            bound.map(BoundExpr::And)
        }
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
    let compatible_type = scalar_type == arrow_type
        || (is_utf8_type(scalar_type) && is_utf8_type(arrow_type))
        || (is_binary_type(scalar_type) && is_binary_type(arrow_type));
    if !compatible_type {
        return None;
    }
    let supported = matches!(
        (col_desc.physical_type(), scalar_type),
        (PhysicalType::BOOLEAN, ArrowType::Boolean)
            | (
                PhysicalType::INT32,
                ArrowType::Int8
                    | ArrowType::Int16
                    | ArrowType::Int32
                    | ArrowType::UInt8
                    | ArrowType::UInt16
                    | ArrowType::UInt32
                    | ArrowType::Date32
                    | ArrowType::Time32(TimeUnit::Second | TimeUnit::Millisecond)
                    | ArrowType::Decimal32(_, _)
            )
            | (
                PhysicalType::INT64,
                ArrowType::Int64
                    | ArrowType::UInt64
                    | ArrowType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
                    | ArrowType::Timestamp(_, _)
                    | ArrowType::Duration(_)
                    | ArrowType::Decimal64(_, _)
            )
            | (PhysicalType::FLOAT, ArrowType::Float32)
            | (PhysicalType::DOUBLE, ArrowType::Float64)
            | (
                PhysicalType::BYTE_ARRAY,
                ArrowType::Utf8
                    | ArrowType::LargeUtf8
                    | ArrowType::Utf8View
                    | ArrowType::Binary
                    | ArrowType::LargeBinary
                    | ArrowType::BinaryView
            )
    ) || matches!(
        (col_desc.physical_type(), scalar_type),
        (PhysicalType::FIXED_LEN_BYTE_ARRAY, ArrowType::Float16) if col_desc.type_length() == 2
    ) || matches!(
        (col_desc.physical_type(), scalar_type),
        (PhysicalType::FIXED_LEN_BYTE_ARRAY, ArrowType::FixedSizeBinary(len))
            if *len > 0 && col_desc.type_length() == *len
    );
    if !supported {
        return None;
    }
    if arr.is_null(0) {
        return Some(BoundScalar::Null);
    }

    match (col_desc.physical_type(), scalar_type) {
        (PhysicalType::BOOLEAN, ArrowType::Boolean) => {
            Some(BoundScalar::Boolean(arr.as_boolean().value(0)))
        }
        (PhysicalType::INT32, ArrowType::Int8) => Some(BoundScalar::Int32(
            arr.as_primitive::<Int8Type>().value(0) as i32,
        )),
        (PhysicalType::INT32, ArrowType::Int16) => Some(BoundScalar::Int32(
            arr.as_primitive::<Int16Type>().value(0) as i32,
        )),
        (PhysicalType::INT32, ArrowType::Int32) => {
            Some(BoundScalar::Int32(arr.as_primitive::<Int32Type>().value(0)))
        }
        (PhysicalType::INT32, ArrowType::UInt8) => Some(BoundScalar::Int32(
            arr.as_primitive::<UInt8Type>().value(0) as i32,
        )),
        (PhysicalType::INT32, ArrowType::UInt16) => Some(BoundScalar::Int32(
            arr.as_primitive::<UInt16Type>().value(0) as i32,
        )),
        (PhysicalType::INT32, ArrowType::UInt32) => Some(BoundScalar::Int32(
            arr.as_primitive::<UInt32Type>().value(0) as i32,
        )),
        (PhysicalType::INT32, ArrowType::Date32) => Some(BoundScalar::Int32(
            arr.as_primitive::<Date32Type>().value(0),
        )),
        (PhysicalType::INT32, ArrowType::Time32(TimeUnit::Second)) => Some(BoundScalar::Int32(
            arr.as_primitive::<Time32SecondType>().value(0),
        )),
        (PhysicalType::INT32, ArrowType::Time32(TimeUnit::Millisecond)) => Some(
            BoundScalar::Int32(arr.as_primitive::<Time32MillisecondType>().value(0)),
        ),
        (PhysicalType::INT32, ArrowType::Decimal32(_, _)) => Some(BoundScalar::Int32(
            arr.as_primitive::<Decimal32Type>().value(0),
        )),
        (PhysicalType::INT64, ArrowType::Int64) => {
            Some(BoundScalar::Int64(arr.as_primitive::<Int64Type>().value(0)))
        }
        (PhysicalType::INT64, ArrowType::UInt64) => Some(BoundScalar::Int64(
            arr.as_primitive::<UInt64Type>().value(0) as i64,
        )),
        (PhysicalType::INT64, ArrowType::Time64(TimeUnit::Microsecond)) => Some(
            BoundScalar::Int64(arr.as_primitive::<Time64MicrosecondType>().value(0)),
        ),
        (PhysicalType::INT64, ArrowType::Time64(TimeUnit::Nanosecond)) => Some(BoundScalar::Int64(
            arr.as_primitive::<Time64NanosecondType>().value(0),
        )),
        (PhysicalType::INT64, ArrowType::Timestamp(TimeUnit::Second, _)) => Some(
            BoundScalar::Int64(arr.as_primitive::<TimestampSecondType>().value(0)),
        ),
        (PhysicalType::INT64, ArrowType::Timestamp(TimeUnit::Millisecond, _)) => Some(
            BoundScalar::Int64(arr.as_primitive::<TimestampMillisecondType>().value(0)),
        ),
        (PhysicalType::INT64, ArrowType::Timestamp(TimeUnit::Microsecond, _)) => Some(
            BoundScalar::Int64(arr.as_primitive::<TimestampMicrosecondType>().value(0)),
        ),
        (PhysicalType::INT64, ArrowType::Timestamp(TimeUnit::Nanosecond, _)) => Some(
            BoundScalar::Int64(arr.as_primitive::<TimestampNanosecondType>().value(0)),
        ),
        (PhysicalType::INT64, ArrowType::Duration(TimeUnit::Second)) => Some(BoundScalar::Int64(
            arr.as_primitive::<DurationSecondType>().value(0),
        )),
        (PhysicalType::INT64, ArrowType::Duration(TimeUnit::Millisecond)) => Some(
            BoundScalar::Int64(arr.as_primitive::<DurationMillisecondType>().value(0)),
        ),
        (PhysicalType::INT64, ArrowType::Duration(TimeUnit::Microsecond)) => Some(
            BoundScalar::Int64(arr.as_primitive::<DurationMicrosecondType>().value(0)),
        ),
        (PhysicalType::INT64, ArrowType::Duration(TimeUnit::Nanosecond)) => Some(
            BoundScalar::Int64(arr.as_primitive::<DurationNanosecondType>().value(0)),
        ),
        (PhysicalType::INT64, ArrowType::Decimal64(_, _)) => Some(BoundScalar::Int64(
            arr.as_primitive::<Decimal64Type>().value(0),
        )),
        (PhysicalType::FLOAT, ArrowType::Float32) => Some(BoundScalar::Float(
            arr.as_primitive::<Float32Type>().value(0),
        )),
        (PhysicalType::DOUBLE, ArrowType::Float64) => Some(BoundScalar::Double(
            arr.as_primitive::<Float64Type>().value(0),
        )),
        (PhysicalType::BYTE_ARRAY, ArrowType::Utf8) => Some(BoundScalar::ByteArray(
            Bytes::copy_from_slice(arr.as_string::<i32>().value(0).as_bytes()),
        )),
        (PhysicalType::BYTE_ARRAY, ArrowType::LargeUtf8) => Some(BoundScalar::ByteArray(
            Bytes::copy_from_slice(arr.as_string::<i64>().value(0).as_bytes()),
        )),
        (PhysicalType::BYTE_ARRAY, ArrowType::Utf8View) => Some(BoundScalar::ByteArray(
            Bytes::copy_from_slice(arr.as_string_view().value(0).as_bytes()),
        )),
        (PhysicalType::BYTE_ARRAY, ArrowType::Binary) => Some(BoundScalar::ByteArray(
            Bytes::copy_from_slice(arr.as_binary::<i32>().value(0)),
        )),
        (PhysicalType::BYTE_ARRAY, ArrowType::LargeBinary) => Some(BoundScalar::ByteArray(
            Bytes::copy_from_slice(arr.as_binary::<i64>().value(0)),
        )),
        (PhysicalType::BYTE_ARRAY, ArrowType::BinaryView) => Some(BoundScalar::ByteArray(
            Bytes::copy_from_slice(arr.as_binary_view().value(0)),
        )),
        (PhysicalType::FIXED_LEN_BYTE_ARRAY, ArrowType::Float16) if col_desc.type_length() == 2 => {
            Some(BoundScalar::Float16(
                arr.as_primitive::<Float16Type>().value(0),
            ))
        }
        (PhysicalType::FIXED_LEN_BYTE_ARRAY, ArrowType::FixedSizeBinary(len))
            if *len > 0 && col_desc.type_length() == *len =>
        {
            Some(BoundScalar::FixedLenByteArray(Bytes::copy_from_slice(
                arr.as_fixed_size_binary().value(0),
            )))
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
    mut pred: impl FnMut(&[u8; N]) -> bool,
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
        .filter_map(|(i, chunk)| pred(chunk).then_some(i as u32))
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
            let bytes = target.to_le_bytes();
            eval_fixed_width_dict::<4>(raw, num_values, |c| *c == bytes)
        }
        BoundScalar::Int64(target) => {
            let bytes = target.to_le_bytes();
            eval_fixed_width_dict::<8>(raw, num_values, |c| *c == bytes)
        }
        BoundScalar::Float16(target) => {
            // Bitwise equality matches `arrow_ord::cmp::eq` (IEEE 754 totalOrder).
            let bytes = target.to_le_bytes();
            eval_fixed_width_dict::<2>(raw, num_values, |c| *c == bytes)
        }
        BoundScalar::Float(target) => {
            let bytes = target.to_le_bytes();
            eval_fixed_width_dict::<4>(raw, num_values, |c| *c == bytes)
        }
        BoundScalar::Double(target) => {
            let bytes = target.to_le_bytes();
            eval_fixed_width_dict::<8>(raw, num_values, |c| *c == bytes)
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

/// Evaluates `expr` directly on dictionary-encoded pages for `leaf_idx`.
///
/// Caller must have verified [`is_all_dictionary_encoded`] for every row group
/// in `row_groups`. Returns `(filters, processed_rows)` for
/// [`ReadPlanBuilder::apply_filter_results`](crate::arrow::arrow_reader::ReadPlanBuilder).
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

    let null_matches = expr.eval_null().is_true();
    let multi_row_group = row_groups.row_groups().nth(1).is_some();
    let mut remaining_selection = prior_selection.cloned();
    let mut filters: Vec<BooleanArray> = Vec::new();
    let mut processed_rows: usize = 0;
    let mut matched_rows: usize = 0;

    'chunks: for page_reader_res in row_groups.column_chunks(leaf_idx)? {
        let mut page_reader = page_reader_res?;
        let mut current_dict: Option<(DictMatch, u32)> = None;

        loop {
            if limit.is_some_and(|lim| matched_rows >= lim)
                || remaining_selection
                    .as_ref()
                    .is_some_and(|s| !s.selects_any())
            {
                break 'chunks;
            }

            if let Some(meta) = page_reader.peek_next_page()? {
                if meta.is_dict {
                    // Only defer the dictionary when scanning multiple row groups with a
                    // prior selection that might skip an entire chunk.
                    if multi_row_group
                        && remaining_selection.is_some()
                        && page_reader.supports_deferred_dictionary()
                    {
                        page_reader.skip_next_page()?;
                        continue;
                    }
                } else if let Some(page_rows) = meta.num_rows.or(meta.num_levels) {
                    let chunk_const = current_dict.as_ref().and_then(|(m, _)| {
                        if matches!(m, DictMatch::None) && !null_matches {
                            Some(false)
                        } else if matches!(m, DictMatch::All)
                            && (null_matches || col_desc.max_def_level() == 0)
                        {
                            Some(true)
                        } else {
                            None
                        }
                    });
                    if let Some(val) = chunk_const {
                        let selected = match remaining_selection.as_mut() {
                            Some(rem) => rem.split_off(page_rows).row_count(),
                            None => page_rows,
                        };
                        page_reader.skip_next_page()?;
                        if selected > 0 {
                            let buf = if val {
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
                                break 'chunks;
                            }
                        }
                        continue;
                    }

                    if let Some(rem) = remaining_selection.as_mut() {
                        let page_sel = rem.split_off(page_rows);
                        if !page_sel.selects_any() {
                            page_reader.skip_next_page()?;
                            continue;
                        }
                        let Some(page) = page_reader.get_next_page()? else {
                            break;
                        };
                        let filter = eval_page_with_dict(
                            &col_desc,
                            page,
                            &mut page_reader,
                            &mut current_dict,
                            expr,
                            null_matches,
                            Some(page_sel),
                        )?;
                        if push_filter(
                            filter,
                            limit,
                            &mut processed_rows,
                            &mut matched_rows,
                            &mut filters,
                        ) {
                            break 'chunks;
                        }
                        continue;
                    }
                }
            }

            let Some(page) = page_reader.get_next_page()? else {
                break;
            };
            match page {
                Page::DictionaryPage {
                    buf,
                    num_values,
                    encoding,
                    ..
                } => {
                    let m = eval_dict_expr(
                        expr,
                        col_desc.as_ref(),
                        &buf,
                        num_values as usize,
                        encoding,
                    )?;
                    current_dict = Some((m, num_values));
                }
                data_page => {
                    let page_rows = data_page.num_values() as usize;
                    let page_sel = match remaining_selection.as_mut() {
                        Some(rem) => {
                            let sel = rem.split_off(page_rows);
                            if !sel.selects_any() {
                                continue;
                            }
                            Some(sel)
                        }
                        None => None,
                    };
                    let filter = eval_page_with_dict(
                        &col_desc,
                        data_page,
                        &mut page_reader,
                        &mut current_dict,
                        expr,
                        null_matches,
                        page_sel,
                    )?;
                    if push_filter(
                        filter,
                        limit,
                        &mut processed_rows,
                        &mut matched_rows,
                        &mut filters,
                    ) {
                        break 'chunks;
                    }
                }
            }
        }
    }

    Ok((filters, processed_rows))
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

fn eval_page_with_dict(
    col_desc: &ColumnDescPtr,
    page: Page,
    page_reader: &mut Box<dyn PageReader>,
    current_dict: &mut Option<(DictMatch, u32)>,
    expr: &BoundExpr,
    null_matches: bool,
    page_selection: Option<RowSelection>,
) -> Result<BooleanArray> {
    if current_dict.is_none()
        && let Some(Page::DictionaryPage {
            buf,
            num_values,
            encoding,
            ..
        }) = page_reader.take_deferred_dictionary()?
    {
        let m = eval_dict_expr(expr, col_desc.as_ref(), &buf, num_values as usize, encoding)?;
        *current_dict = Some((m, num_values));
    }

    let (dict_match, dict_len) = current_dict.as_ref().ok_or_else(|| {
        general_err!("Dictionary-encoded data page encountered without a dictionary page")
    })?;
    evaluate_dict_data_page(
        col_desc,
        page,
        dict_match,
        *dict_len,
        null_matches,
        page_selection,
    )
}

fn evaluate_dict_data_page(
    col_desc: &ColumnDescPtr,
    page: Page,
    dict_match: &DictMatch,
    dict_len: u32,
    null_matches: bool,
    page_selection: Option<RowSelection>,
) -> Result<BooleanArray> {
    if !matches!(
        page.encoding(),
        Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY
    ) {
        return Err(general_err!(
            "Expected dictionary-encoded data page, got {}",
            page.encoding()
        ));
    }

    let page_rows = page.num_values() as usize;
    let selected_rows = page_selection
        .as_ref()
        .map(|s| s.row_count())
        .unwrap_or(page_rows);
    if selected_rows == 0 {
        return Ok(BooleanArray::new(BooleanBuffer::new_unset(0), None));
    }

    // All-null DataPageV2 may have an empty value payload; short-circuit in O(1).
    if let Page::DataPageV2 {
        num_values,
        num_nulls,
        ..
    } = &page
        && num_nulls == num_values
    {
        let buf = if null_matches {
            BooleanBuffer::new_set(selected_rows)
        } else {
            BooleanBuffer::new_unset(selected_rows)
        };
        return Ok(BooleanArray::new(buf, None));
    }

    // O(1) short-circuits skipping both definition levels and RLE indices.
    if matches!(dict_match, DictMatch::None) && !null_matches {
        return Ok(BooleanArray::new(
            BooleanBuffer::new_unset(selected_rows),
            None,
        ));
    }
    if matches!(dict_match, DictMatch::All) && (null_matches || col_desc.max_def_level() == 0) {
        return Ok(BooleanArray::new(
            BooleanBuffer::new_set(selected_rows),
            None,
        ));
    }

    let max_def_level = col_desc.max_def_level();
    let (def_levels_data, value_data) = split_data_page(page, max_def_level)?;

    let mut def_decoder = match def_levels_data {
        Some((def_encoding, def_bytes)) => {
            let mut dec = DefinitionLevelBufferDecoder::new(max_def_level, max_def_level == 1);
            dec.set_data(def_encoding, def_bytes)?;
            Some(dec)
        }
        None => None,
    };

    let need_rle = !matches!(dict_match, DictMatch::All);
    let mut rle_decoder: Option<RleDecoder> = None;
    let mut rle_scratch = [0u32; 1024];
    let mut def_buf = def_decoder
        .is_some()
        .then(|| DefinitionLevelBuffer::new(col_desc, max_def_level == 1));
    let mut non_null_out = BooleanBufferBuilder::new(0);
    let mut out = BooleanBufferBuilder::new(selected_rows);

    let eval_selector = |selector: RowSelector,
                         def_decoder: &mut Option<DefinitionLevelBufferDecoder>,
                         def_buf: &mut Option<DefinitionLevelBuffer>,
                         rle_decoder: &mut Option<RleDecoder>,
                         rle_scratch: &mut [u32; 1024],
                         non_null_out: &mut BooleanBufferBuilder,
                         out: &mut BooleanBufferBuilder|
     -> Result<()> {
        if selector.row_count == 0 {
            return Ok(());
        }
        if selector.skip {
            let non_nulls = match def_decoder.as_mut() {
                Some(dec) => {
                    let (vals, levels) = dec.skip_def_levels(selector.row_count)?;
                    if levels != selector.row_count {
                        return Err(general_err!(
                            "Expected to skip {} definition levels, skipped {levels}",
                            selector.row_count
                        ));
                    }
                    vals
                }
                None => selector.row_count,
            };
            if need_rle && non_nulls > 0 {
                let rle = get_or_init_rle(rle_decoder, &value_data)?;
                if rle.skip(non_nulls)? != non_nulls {
                    return Err(general_err!("Truncated dictionary indices while skipping"));
                }
            }
            return Ok(());
        }

        match def_decoder.as_mut() {
            None => {
                let rle = get_or_init_rle(rle_decoder, &value_data)?;
                eval_rle_into(
                    rle,
                    selector.row_count,
                    rle_scratch,
                    dict_len,
                    dict_match,
                    out,
                )
            }
            Some(dec) => {
                let def_buf = def_buf.as_mut().unwrap();
                let (non_nulls, levels) = dec.read_def_levels(def_buf, selector.row_count)?;
                if levels != selector.row_count {
                    return Err(general_err!(
                        "Expected to read {} definition levels, read {levels}",
                        selector.row_count
                    ));
                }
                let bitmask = def_buf.consume_bitmask();
                // Drain nested def levels if Full mode is active so buffer stays bounded.
                let _ = def_buf.consume_levels();
                match (need_rle, bitmask) {
                    (false, None) => {
                        out.append_n(selector.row_count, true);
                        Ok(())
                    }
                    (false, Some(mask)) => {
                        out.append_buffer(&BooleanBuffer::new(mask, 0, selector.row_count));
                        Ok(())
                    }
                    (true, None) => {
                        let rle = get_or_init_rle(rle_decoder, &value_data)?;
                        eval_rle_into(rle, non_nulls, rle_scratch, dict_len, dict_match, out)
                    }
                    (true, Some(mask)) => {
                        if non_nulls == 0 {
                            out.append_n(selector.row_count, null_matches);
                            return Ok(());
                        }
                        if non_nulls == selector.row_count {
                            let rle = get_or_init_rle(rle_decoder, &value_data)?;
                            return eval_rle_into(
                                rle,
                                non_nulls,
                                rle_scratch,
                                dict_len,
                                dict_match,
                                out,
                            );
                        }
                        let valid = BooleanBuffer::new(mask, 0, selector.row_count);
                        let rle = get_or_init_rle(rle_decoder, &value_data)?;
                        non_null_out.truncate(0);
                        eval_rle_into(
                            rle,
                            non_nulls,
                            rle_scratch,
                            dict_len,
                            dict_match,
                            non_null_out,
                        )?;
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
                        if prev_end < selector.row_count {
                            out.append_n(selector.row_count - prev_end, null_matches);
                        }
                        Ok(())
                    }
                }
            }
        }
    };

    match page_selection.as_ref() {
        None => eval_selector(
            RowSelector::select(page_rows),
            &mut def_decoder,
            &mut def_buf,
            &mut rle_decoder,
            &mut rle_scratch,
            &mut non_null_out,
            &mut out,
        )?,
        Some(sel) if sel.as_mask().is_some() => {
            for selector in MaskRunIter::new(sel.as_mask().unwrap()) {
                if out.len() == selected_rows {
                    break;
                }
                eval_selector(
                    selector,
                    &mut def_decoder,
                    &mut def_buf,
                    &mut rle_decoder,
                    &mut rle_scratch,
                    &mut non_null_out,
                    &mut out,
                )?;
            }
        }
        Some(sel) => {
            for &selector in sel.iter() {
                if out.len() == selected_rows {
                    break;
                }
                eval_selector(
                    selector,
                    &mut def_decoder,
                    &mut def_buf,
                    &mut rle_decoder,
                    &mut rle_scratch,
                    &mut non_null_out,
                    &mut out,
                )?;
            }
        }
    }

    Ok(BooleanArray::new(out.finish(), None))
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

fn split_data_page(page: Page, max_def_level: i16) -> Result<(Option<(Encoding, Bytes)>, Bytes)> {
    match page {
        Page::DataPage {
            buf,
            num_values,
            def_level_encoding,
            ..
        } => {
            let mut offset = 0usize;
            let def_levels = if max_def_level > 0 {
                let (bytes_read, level_data) =
                    parse_v1_level(max_def_level, num_values, def_level_encoding, buf.clone())?;
                offset += bytes_read;
                Some((def_level_encoding, level_data))
            } else {
                None
            };
            Ok((def_levels, buf.slice(offset..)))
        }
        Page::DataPageV2 {
            buf,
            num_values,
            num_nulls,
            def_levels_byte_len,
            rep_levels_byte_len,
            ..
        } => {
            if num_nulls > num_values {
                return Err(general_err!(
                    "more nulls than values in page, contained {num_values} values and {num_nulls} nulls"
                ));
            }
            let rep_len = rep_levels_byte_len as usize;
            let def_end = rep_len
                .checked_add(def_levels_byte_len as usize)
                .ok_or_else(|| general_err!("data page v2 level length overflow"))?;
            if def_end > buf.len() {
                return Err(eof_err!(
                    "data page v2 truncated: level end {def_end} > buffer len {}",
                    buf.len()
                ));
            }
            let def_levels =
                (max_def_level > 0).then(|| (Encoding::RLE, buf.slice(rep_len..def_end)));
            Ok((def_levels, buf.slice(def_end..)))
        }
        Page::DictionaryPage { .. } => {
            Err(general_err!("unexpected dictionary page in data page path"))
        }
    }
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
        ArrayRef, FixedSizeBinaryArray, Float16Array, Float32Array, Float64Array, Int32Array,
        Int64Array, RecordBatch, Scalar, StringArray, new_null_array,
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
                panic!("ArrowPredicate::evaluate should not be called for dictionary pushdown")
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
                        let actual = read_ids(
                            data.clone(),
                            RowFilter::new(vec![panic_on_eval(mask.clone(), expr.clone())]),
                            None,
                            None,
                            policy,
                            use_push,
                        );
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn dict_pushdown_all_physical_types_and_float_edge_cases() {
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
                    FixedSizeBinaryArray::try_from_iter([b"bbbb".as_slice()].into_iter()).unwrap(),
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
            let actual = read_ids(
                data.clone(),
                RowFilter::new(vec![panic_on_eval(ProjectionMask::leaves(ps, [col]), expr)]),
                None,
                None,
                RowSelectionPolicy::Selectors,
                false,
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn dict_pushdown_and_selection_limit_and_plain_fallback() {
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

        // Cross-column AND + prior selection + limit (sync & push)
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

        // Non-dictionary (PLAIN) file transparently falls back to ArrowPredicate::evaluate.
        let plain_data = write_parquet(
            &batch,
            WriterProperties::builder()
                .set_dictionary_enabled(false)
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
                plain_data,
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
    fn dict_pushdown_rejects_non_dict_data_page() {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))]).unwrap();
        let data = write_parquet(&batch, WriterProperties::builder().build());
        let meta = ParquetRecordBatchReaderBuilder::try_new(data)
            .unwrap()
            .metadata()
            .clone();
        let col_desc = meta.file_metadata().schema_descr().column(0);
        let plain_page = Page::DataPage {
            buf: Bytes::from_static(&[1, 0, 0, 0]),
            num_values: 1,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        };
        let err =
            evaluate_dict_data_page(&col_desc, plain_page, &DictMatch::Single(0), 1, false, None)
                .expect_err("expected non-dictionary data page error");
        assert!(
            err.to_string()
                .contains("Expected dictionary-encoded data page")
        );
    }

    #[test]
    fn dict_pushdown_handles_all_null_v1_v2_pages_and_zero_len_flba() {
        // Page 0 has values (so dictionary is non-empty), page 1 is all nulls.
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

        // FixedSizeBinary(0) / invalid type_length must return None / Err rather than panicking.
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
        // Single-entry dictionary (DictMatch::All) with nulls must still exclude NULLs.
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

        // Load with OffsetIndex enabled so push_decoder uses ColumnChunkData::Sparse
        // and omits middle pages completely when prior_selection skips them.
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
        use arrow_array::{
            Date32Array, Int8Array, StringViewArray, TimestampMicrosecondArray, UInt32Array,
        };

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

        // Fragmented alternating mask (exercises MaskRunIter + append_packed_range + trailing skip).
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
    fn dict_pushdown_mixed_row_groups_with_projected_filter_column() {
        // RG 0 is dictionary-encoded (low cardinality), RG 1 overflows to PLAIN.
        // The filtered column is also projected in the output to exercise RowGroupCache.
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

        let mask = ProjectionMask::leaves(meta.file_metadata().schema_descr(), [1]);
        let expected: Vec<_> = s_vals
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (v.as_deref() == Some("target")).then_some(Some(i as i32)))
            .collect();

        for use_push in [false, true] {
            let pred = ArrowPredicateFn::new(mask.clone(), |batch| {
                let col = batch.column(0).as_string::<i32>();
                Ok(col.iter().map(|v| Some(v == Some("target"))).collect())
            })
            .with_pushdown_expr(eq_str("target"));
            assert_eq!(
                read_ids(
                    data.clone(),
                    RowFilter::new(vec![Box::new(pred)]),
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
