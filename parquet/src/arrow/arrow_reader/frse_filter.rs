// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Compressed-domain predicate evaluation over [`Encoding::FRSE`] Parquet pages.

use std::ops::Bound;

use arrow_array::BooleanArray;
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder};
use bytes::Bytes;

use crate::arrow::ProjectionMask;
use crate::arrow::array_reader::RowGroups;
use crate::arrow::arrow_reader::{CompressedStringPredicate, RowSelection};
use crate::basic::{Encoding, Type};
use crate::column::page::Page;
use crate::column::reader::decoder::{
    ColumnLevelDecoder, DefinitionLevelDecoder, DefinitionLevelDecoderImpl,
};
use crate::column::reader::parse_v1_level;
use crate::errors::{ParquetError, Result};
use crate::file::metadata::ParquetMetaData;

/// Attempt to evaluate a single-column [`CompressedStringPredicate`] directly on compressed
/// [`Encoding::FRSE`] pages in `row_group`, without materializing Arrow arrays.
///
/// Returns `Ok(None)` if the column is not a simple non-repeated FRSE `BYTE_ARRAY` column,
/// contains any non-FRSE page, or requires Unicode case-folding not covered by FRSE's ASCII
/// case-insensitive matcher — in which case the caller falls back to standard Arrow evaluation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_evaluate_frse_predicate(
    row_group: &dyn RowGroups,
    metadata: &ParquetMetaData,
    row_group_idx: usize,
    row_count: usize,
    projection: &ProjectionMask,
    predicate: &CompressedStringPredicate,
    selection: Option<&RowSelection>,
    limit: Option<usize>,
) -> Result<Option<BooleanArray>> {
    let schema = metadata.file_metadata().schema_descr();
    let Some(col_idx) = single_frse_leaf_column(projection, schema) else {
        return Ok(None);
    };
    let col_descr = schema.column(col_idx);
    let max_def_level = col_descr.max_def_level();
    if max_def_level > 1 {
        return Ok(None);
    }

    // Fast reject if column metadata doesn't advertise an encoded string format
    // that supports this predicate.
    let col_meta = metadata.row_group(row_group_idx).column(col_idx);
    if !col_meta
        .encodings()
        .any(|enc| encoding_supports_predicate(enc, predicate))
    {
        return Ok(None);
    }

    // Case-insensitive predicates with non-ASCII needles fall back to DataFusion's Unicode matcher.
    match predicate {
        CompressedStringPredicate::Like {
            pattern,
            case_insensitive: true,
            ..
        } if !pattern.is_ascii() => return Ok(None),
        CompressedStringPredicate::Contains {
            needle,
            case_insensitive: true,
            ..
        } if !needle.is_ascii() => return Ok(None),
        _ => {}
    }

    // `RowSelection` may omit trailing skips so `buf.len() <= row_count`.
    let sel_mask: Option<BooleanBuffer> = selection.map(|sel| sel.clone().into_boolean_buffer());
    let expected_len = sel_mask
        .as_ref()
        .map_or(row_count, |m| m.count_set_bits());
    if expected_len == 0 {
        return Ok(Some(BooleanArray::new(BooleanBuffer::new_unset(0), None)));
    }

    let mut page_iter = row_group.column_chunks(col_idx)?;
    let Some(page_reader_res) = page_iter.next() else {
        return Ok(None);
    };
    let mut page_reader = page_reader_res?;

    let mut out = BooleanBufferBuilder::new(expected_len);
    let mut row_cursor: usize = 0;
    let mut matched: usize = 0;
    let mut def_levels: Vec<i16> = Vec::new();
    let mut hit_bitmap: Vec<u64> = Vec::new();
    let mut page_sel_words: Vec<u64> = Vec::new();

    while row_cursor < row_count {
        if let Some(lim) = limit
            && matched >= lim
        {
            break;
        }
        if sel_mask.as_ref().is_some_and(|m| row_cursor >= m.len()) {
            break;
        }

        // Skip unselected pages via offset index before decompressing or opening them.
        if let Some(ref mask) = sel_mask
            && let Some(meta) = page_reader.peek_next_page()?
            && let Some(page_rows) = meta.num_rows.or(meta.num_levels)
            && page_rows > 0
            && row_cursor + page_rows <= row_count
            && sel_count(mask, row_cursor, page_rows) == 0
        {
            page_reader.skip_next_page()?;
            row_cursor += page_rows;
            continue;
        }

        let Some(page) = page_reader.get_next_page()? else {
            break;
        };

        let (page_encoding, page_rows, mut def_data, payload_bytes) = match page {
            Page::DataPage {
                buf,
                num_values,
                encoding,
                def_level_encoding,
                ..
            } => {
                if !matches!(encoding, Encoding::FRSE | Encoding::FSST | Encoding::ONPAIR) {
                    return Ok(None);
                }
                let (def_info, data_off) = if max_def_level > 0 {
                    let (bytes_read, level_data) =
                        parse_v1_level(max_def_level, num_values, def_level_encoding, buf.clone())?;
                    (Some((def_level_encoding, level_data)), bytes_read)
                } else {
                    (None, 0)
                };
                (encoding, num_values as usize, def_info, buf.slice(data_off..))
            }
            Page::DataPageV2 {
                buf,
                num_values,
                encoding,
                def_levels_byte_len,
                rep_levels_byte_len,
                ..
            } => {
                if !encoding_supports_predicate(encoding, predicate) {
                    return Ok(None);
                }
                let rep_len = rep_levels_byte_len as usize;
                let def_len = def_levels_byte_len as usize;
                let levels_end = rep_len
                    .checked_add(def_len)
                    .filter(|&end| end <= buf.len())
                    .ok_or_else(|| {
                        general_err!("Invalid DataPageV2 level lengths exceeding page buffer")
                    })?;
                let def_info = if max_def_level > 0 {
                    Some((Encoding::RLE, buf.slice(rep_len..levels_end)))
                } else {
                    None
                };
                (encoding, num_values as usize, def_info, buf.slice(levels_end..))
            }
            Page::DictionaryPage { .. } => return Ok(None),
        };

        if row_cursor.checked_add(page_rows).is_none_or(|end| end > row_count) {
            return Err(general_err!(
                "Invalid encoded page: page row range exceeds row group row_count ({row_count})"
            ));
        }
        if !encoding_supports_predicate(page_encoding, predicate) {
            return Ok(None);
        }

        let active_in_page = match &sel_mask {
            None => page_rows,
            Some(mask) => sel_count(mask, row_cursor, page_rows),
        };
        if active_in_page == 0 {
            row_cursor += page_rows;
            continue;
        }

        // Handle IS NULL / IS NOT NULL without opening the encoded page at all.
        if matches!(
            predicate,
            CompressedStringPredicate::IsNull | CompressedStringPredicate::IsNotNull
        ) {
            let want_null = matches!(predicate, CompressedStringPredicate::IsNull);
            if max_def_level == 0 {
                let val = !want_null;
                append_uniform_with_limit(&mut out, active_in_page, val, limit, &mut matched);
            } else {
                decode_def_levels(max_def_level, def_data.take(), page_rows, &mut def_levels)?;
                for (r, &d) in def_levels.iter().enumerate() {
                    if sel_mask.as_ref().is_none_or(|m| sel_bit(m, row_cursor + r)) {
                        let is_match = (d == 0) == want_null;
                        push_bit_with_limit(&mut out, is_match, limit, &mut matched);
                    }
                }
            }
            row_cursor += page_rows;
            continue;
        }

        let expected_vals = (max_def_level == 0).then_some(page_rows);
        let (valid_count, def_decoded) = if page_encoding == Encoding::FSST {
            let fsst_page = crate::encodings::decoding::fsst_onpair_decoder::FsstPage::open(
                payload_bytes,
                page_rows,
                expected_vals,
            )?;
            let n = fsst_page.num_rows;
            if !eval_fsst_page_filter(&fsst_page, predicate, &mut hit_bitmap) {
                return Ok(None);
            }
            (n, false)
        } else if page_encoding == Encoding::ONPAIR {
            let onpair_page = crate::encodings::decoding::fsst_onpair_decoder::OnPairPage::open(
                payload_bytes,
                page_rows,
                expected_vals,
            )?;
            let n = onpair_page.num_rows;
            if !eval_onpair_page_filter(&onpair_page, predicate, &mut hit_bitmap)? {
                return Ok(None);
            }
            (n, false)
        } else {
            let frse_page = frse::FrsePage::open_trusted(&payload_bytes)
                .map_err(|e| general_err!("Invalid FRSE page: {e}"))?;

            // Fall back to DataFusion's Unicode ILIKE if the page contains non-ASCII bytes.
            if matches!(
                predicate,
                CompressedStringPredicate::Like {
                    case_insensitive: true,
                    ..
                } | CompressedStringPredicate::Contains {
                    case_insensitive: true,
                    ..
                }
            ) && !frse_page.is_ascii()
            {
                return Ok(None);
            }

            // O(1) / O(log D) page-level pruning before touching values or def levels.
            if !page_might_match(frse_page, predicate) {
                out.append_n(active_in_page, false);
                row_cursor += page_rows;
                continue;
            }

            let valid_count = frse_page.row_count() as usize;
            if valid_count == 0 {
                out.append_n(active_in_page, false);
                row_cursor += page_rows;
                continue;
            }

            let (mask_opt, def_decoded) = if max_def_level == 0 {
                if valid_count != page_rows {
                    return Err(general_err!(
                        "Invalid FRSE page: expected {page_rows} values, got {valid_count}"
                    ));
                }
                let mask_opt = if let Some(ref mask) = sel_mask {
                    fill_selection_words(mask, row_cursor, page_rows, &mut page_sel_words);
                    Some(page_sel_words.as_slice())
                } else {
                    None
                };
                (mask_opt, false)
            } else {
                decode_def_levels(max_def_level, def_data.take(), page_rows, &mut def_levels)?;
                let mask_opt = if let Some(ref mask) = sel_mask {
                    let words = valid_count.div_ceil(64);
                    page_sel_words.clear();
                    page_sel_words.resize(words, 0);
                    let mut val_idx = 0usize;
                    for (r, &d) in def_levels.iter().enumerate() {
                        if d == max_def_level {
                            if sel_bit(mask, row_cursor + r) {
                                page_sel_words[val_idx >> 6] |= 1u64 << (val_idx & 63);
                            }
                            val_idx += 1;
                        }
                    }
                    if val_idx != valid_count {
                        return Err(general_err!(
                            "Invalid FRSE page: expected {val_idx} valid values, got {valid_count}"
                        ));
                    }
                    Some(page_sel_words.as_slice())
                } else {
                    None
                };
                (mask_opt, true)
            };
            eval_frse_page_filter(frse_page, predicate, mask_opt, &mut hit_bitmap)?;
            (valid_count, def_decoded)
        };

        emit_page_hits(
            &hit_bitmap,
            valid_count,
            max_def_level,
            def_decoded,
            def_data,
            &mut def_levels,
            sel_mask.as_ref(),
            row_cursor,
            page_rows,
            active_in_page,
            limit,
            &mut matched,
            &mut out,
        )?;

        row_cursor += page_rows;
    }

    // Pad tail if `limit` short-circuited before exhausting all pages.
    if out.len() < expected_len {
        out.append_n(expected_len - out.len(), false);
    }
    debug_assert_eq!(out.len(), expected_len);
    Ok(Some(BooleanArray::new(out.finish(), None)))
}

fn single_frse_leaf_column(
    projection: &ProjectionMask,
    schema: &crate::schema::types::SchemaDescriptor,
) -> Option<usize> {
    let mut leaves = (0..schema.num_columns()).filter(|idx| projection.leaf_included(*idx));
    let col_idx = leaves.next()?;
    if leaves.next().is_some() {
        return None;
    }
    let col = schema.column(col_idx);
    if col.path().parts().len() != 1
        || col.max_rep_level() != 0
        || col.physical_type() != Type::BYTE_ARRAY
    {
        return None;
    }
    Some(col_idx)
}

fn decode_def_levels(
    max_def_level: i16,
    def_data: Option<(Encoding, Bytes)>,
    page_rows: usize,
    out: &mut Vec<i16>,
) -> Result<()> {
    out.clear();
    let Some((encoding, data)) = def_data else {
        out.resize(page_rows, max_def_level);
        return Ok(());
    };
    let mut decoder = DefinitionLevelDecoderImpl::new(max_def_level);
    decoder.set_data(encoding, data)?;
    let (_, read) = decoder.read_def_levels(out, page_rows)?;
    if read != page_rows {
        return Err(general_err!(
            "Invalid encoded page: expected {page_rows} definition levels, got {read}"
        ));
    }
    Ok(())
}

fn page_might_match(page: frse::FrsePage<'_>, predicate: &CompressedStringPredicate) -> bool {
    let prune = page.prune();
    match predicate {
        CompressedStringPredicate::Eq(v) => prune.might_contain(v),
        CompressedStringPredicate::Lt(v) => {
            prune.might_contain_range(Bound::Unbounded, Bound::Excluded(v.as_slice()))
        }
        CompressedStringPredicate::Le(v) => {
            prune.might_contain_range(Bound::Unbounded, Bound::Included(v.as_slice()))
        }
        CompressedStringPredicate::Gt(v) => {
            prune.might_contain_range(Bound::Excluded(v.as_slice()), Bound::Unbounded)
        }
        CompressedStringPredicate::Ge(v) => {
            prune.might_contain_range(Bound::Included(v.as_slice()), Bound::Unbounded)
        }
        CompressedStringPredicate::In {
            values,
            negated: false,
        } => values.iter().any(|v| prune.might_contain(v)),
        CompressedStringPredicate::Like {
            pattern,
            case_insensitive: false,
            negated: false,
        } => prune.might_contain_like(pattern),
        _ => true,
    }
}

fn eval_frse_page_filter(
    page: frse::FrsePage<'_>,
    predicate: &CompressedStringPredicate,
    selection_mask: Option<&[u64]>,
    out_bitmap: &mut Vec<u64>,
) -> Result<()> {
    let mut filter = page.filter();
    if let Some(mask) = selection_mask {
        filter = filter.with_selection_mask(mask);
    }
    let negated = match predicate {
        CompressedStringPredicate::Eq(v) => {
            filter
                .eq(v, out_bitmap)
                .map_err(|e| general_err!("FRSE filter error: {e}"))?;
            false
        }
        CompressedStringPredicate::Ne(v) => {
            filter
                .ne(v, out_bitmap)
                .map_err(|e| general_err!("FRSE filter error: {e}"))?;
            false
        }
        CompressedStringPredicate::Lt(v) => {
            filter
                .lt(v, out_bitmap)
                .map_err(|e| general_err!("FRSE filter error: {e}"))?;
            false
        }
        CompressedStringPredicate::Le(v) => {
            filter
                .le(v, out_bitmap)
                .map_err(|e| general_err!("FRSE filter error: {e}"))?;
            false
        }
        CompressedStringPredicate::Gt(v) => {
            filter
                .gt(v, out_bitmap)
                .map_err(|e| general_err!("FRSE filter error: {e}"))?;
            false
        }
        CompressedStringPredicate::Ge(v) => {
            filter
                .ge(v, out_bitmap)
                .map_err(|e| general_err!("FRSE filter error: {e}"))?;
            false
        }
        CompressedStringPredicate::In { values, negated } => {
            let refs: Vec<&[u8]> = values.iter().map(Vec::as_slice).collect();
            filter
                .in_values(&refs, out_bitmap)
                .map_err(|e| general_err!("FRSE filter error: {e}"))?;
            *negated
        }
        CompressedStringPredicate::Like {
            pattern,
            case_insensitive,
            negated,
        } => {
            if *case_insensitive {
                filter = filter.ignore_ascii_case();
            }
            filter
                .like(pattern, out_bitmap)
                .map_err(|e| general_err!("FRSE filter error: {e}"))?;
            *negated
        }
        CompressedStringPredicate::Contains {
            needle,
            case_insensitive,
            negated,
        } => {
            if *case_insensitive {
                filter = filter.ignore_ascii_case();
            }
            filter
                .contains(needle, out_bitmap)
                .map_err(|e| general_err!("FRSE filter error: {e}"))?;
            *negated
        }
        CompressedStringPredicate::IsNull | CompressedStringPredicate::IsNotNull => {
            unreachable!("IsNull/IsNotNull handled before eval_frse_page_filter")
        }
    };

    if negated {
        negate_bitmap(out_bitmap, page.row_count() as usize, selection_mask);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn emit_page_hits(
    hit_bitmap: &[u64],
    valid_count: usize,
    max_def_level: i16,
    def_decoded: bool,
    def_data: Option<(Encoding, Bytes)>,
    def_levels: &mut Vec<i16>,
    sel_mask: Option<&BooleanBuffer>,
    row_cursor: usize,
    page_rows: usize,
    active_in_page: usize,
    limit: Option<usize>,
    matched: &mut usize,
    out: &mut BooleanBufferBuilder,
) -> Result<()> {
    if valid_count == 0 {
        out.append_n(active_in_page, false);
        return Ok(());
    }
    if max_def_level == 0 {
        if let Some(mask) = sel_mask {
            for r in 0..page_rows {
                if sel_bit(mask, row_cursor + r) {
                    push_bit_with_limit(out, get_bit(hit_bitmap, r), limit, matched);
                }
            }
        } else if limit.is_none() {
            append_u64_bitmap(out, hit_bitmap, page_rows);
        } else {
            for r in 0..page_rows {
                push_bit_with_limit(out, get_bit(hit_bitmap, r), limit, matched);
            }
        }
    } else {
        if !def_decoded {
            decode_def_levels(max_def_level, def_data, page_rows, def_levels)?;
        }
        let mut val_idx = 0usize;
        for (r, &d) in def_levels.iter().enumerate() {
            if d == max_def_level {
                if val_idx >= valid_count {
                    return Err(general_err!(
                        "Invalid encoded page: definition levels exceed valid value count ({valid_count})"
                    ));
                }
                let is_match = get_bit(hit_bitmap, val_idx);
                val_idx += 1;
                if sel_mask.is_none_or(|m| sel_bit(m, row_cursor + r)) {
                    push_bit_with_limit(out, is_match, limit, matched);
                }
            } else if sel_mask.is_none_or(|m| sel_bit(m, row_cursor + r)) {
                out.append(false);
            }
        }
    }
    Ok(())
}

#[inline]
fn sel_count(mask: &BooleanBuffer, start: usize, len: usize) -> usize {
    if start >= mask.len() {
        return 0;
    }
    let avail = (mask.len() - start).min(len);
    mask.slice(start, avail).count_set_bits()
}

#[inline]
fn sel_bit(mask: &BooleanBuffer, idx: usize) -> bool {
    idx < mask.len() && mask.value(idx)
}

#[inline]
fn get_bit(bitmap: &[u64], idx: usize) -> bool {
    ((bitmap[idx >> 6] >> (idx & 63)) & 1) != 0
}

fn fill_selection_words(mask: &BooleanBuffer, start: usize, len: usize, out: &mut Vec<u64>) {
    let n_words = len.div_ceil(64);
    out.clear();
    out.resize(n_words, 0);
    let avail = mask.len().saturating_sub(start).min(len);
    for i in 0..avail {
        if mask.value(start + i) {
            out[i >> 6] |= 1u64 << (i & 63);
        }
    }
}

fn append_u64_bitmap(out: &mut BooleanBufferBuilder, bitmap: &[u64], len: usize) {
    let full_words = len / 64;
    for &w in &bitmap[..full_words] {
        out.append_packed_range(0..64, &w.to_le_bytes());
    }
    let rem = len & 63;
    if rem != 0 {
        let w = bitmap[full_words];
        out.append_packed_range(0..rem, &w.to_le_bytes());
    }
}

#[inline]
fn push_bit_with_limit(
    out: &mut BooleanBufferBuilder,
    is_match: bool,
    limit: Option<usize>,
    matched: &mut usize,
) {
    if is_match && limit.is_none_or(|lim| *matched < lim) {
        *matched += 1;
        out.append(true);
    } else {
        out.append(false);
    }
}

fn append_uniform_with_limit(
    out: &mut BooleanBufferBuilder,
    count: usize,
    val: bool,
    limit: Option<usize>,
    matched: &mut usize,
) {
    if !val {
        out.append_n(count, false);
        return;
    }
    match limit {
        None => {
            *matched += count;
            out.append_n(count, true);
        }
        Some(lim) => {
            let take = lim.saturating_sub(*matched).min(count);
            *matched += take;
            out.append_n(take, true);
            if take < count {
                out.append_n(count - take, false);
            }
        }
    }
}

fn eval_fsst_page_filter(
    page: &crate::encodings::decoding::fsst_onpair_decoder::FsstPage,
    predicate: &CompressedStringPredicate,
    out_bitmap: &mut Vec<u64>,
) -> bool {
    let n = page.num_rows;
    let n_words = n.div_ceil(64);
    out_bitmap.clear();
    out_bitmap.resize(n_words, 0);
    if n == 0 {
        return true;
    }
    match predicate {
        CompressedStringPredicate::Eq(v) | CompressedStringPredicate::Ne(v) => {
            let want_eq = matches!(predicate, CompressedStringPredicate::Eq(_));
            let comp_needle = if page.total_raw == 0 {
                if v.is_empty() {
                    Vec::new()
                } else {
                    if !want_eq {
                        set_all_bits(out_bitmap, n);
                    }
                    return true;
                }
            } else {
                page.compressor().compress(v)
            };
            for r in 0..n {
                if (page.row_compressed(r) == comp_needle.as_slice()) == want_eq {
                    out_bitmap[r >> 6] |= 1u64 << (r & 63);
                }
            }
            true
        }
        CompressedStringPredicate::In { values, negated } => {
            let comp_needles: Vec<Vec<u8>> = if page.total_raw == 0 {
                let has_empty = values.iter().any(|v| v.is_empty());
                if has_empty != *negated {
                    set_all_bits(out_bitmap, n);
                }
                return true;
            } else {
                let c = page.compressor();
                values.iter().map(|v| c.compress(v)).collect()
            };
            for r in 0..n {
                let row = page.row_compressed(r);
                let hit = comp_needles.iter().any(|cn| cn.as_slice() == row);
                if hit != *negated {
                    out_bitmap[r >> 6] |= 1u64 << (r & 63);
                }
            }
            true
        }
        _ => false,
    }
}

fn eval_onpair_page_filter(
    page: &crate::encodings::decoding::fsst_onpair_decoder::OnPairPage,
    predicate: &CompressedStringPredicate,
    out_bitmap: &mut Vec<u64>,
) -> Result<bool> {
    let n = page.num_rows;
    let n_words = n.div_ceil(64);
    out_bitmap.clear();
    out_bitmap.resize(n_words, 0);
    if n == 0 {
        return Ok(true);
    }
    if page.total_raw == 0 {
        return Ok(false);
    }
    let view = page.column_view()?;
    let mark_rows = |rows: &[usize], bitmap: &mut [u64]| {
        for &r in rows {
            bitmap[r >> 6] |= 1u64 << (r & 63);
        }
    };
    let negated = match predicate {
        CompressedStringPredicate::Eq(v) => {
            mark_rows(&view.rows_equal_to(v), out_bitmap);
            false
        }
        CompressedStringPredicate::Ne(v) => {
            mark_rows(&view.rows_equal_to(v), out_bitmap);
            true
        }
        CompressedStringPredicate::In { values, negated } => {
            for v in values {
                mark_rows(&view.rows_equal_to(v), out_bitmap);
            }
            *negated
        }
        CompressedStringPredicate::Contains {
            needle,
            case_insensitive: false,
            negated,
        } => {
            if needle.is_empty() {
                set_all_bits(out_bitmap, n);
            } else if let Ok(rows) = view.rows_containing(needle) {
                mark_rows(&rows, out_bitmap);
            } else {
                return Ok(false);
            }
            *negated
        }
        CompressedStringPredicate::Like {
            pattern,
            case_insensitive: false,
            negated,
        } => {
            match parse_simple_like(pattern) {
                Some(SimpleLike::Exact(lit)) => mark_rows(&view.rows_equal_to(&lit), out_bitmap),
                Some(SimpleLike::Prefix(prefix)) => {
                    if prefix.is_empty() {
                        set_all_bits(out_bitmap, n);
                    } else {
                        mark_rows(&view.rows_starting_with(&prefix), out_bitmap);
                    }
                }
                Some(SimpleLike::Contains(needle)) => {
                    if needle.is_empty() {
                        set_all_bits(out_bitmap, n);
                    } else if let Ok(rows) = view.rows_containing(&needle) {
                        mark_rows(&rows, out_bitmap);
                    } else {
                        return Ok(false);
                    }
                }
                None => return Ok(false),
            }
            *negated
        }
        _ => return Ok(false),
    };
    if negated {
        negate_bitmap(out_bitmap, n, None);
    }
    Ok(true)
}

enum SimpleLike {
    Exact(Vec<u8>),
    Prefix(Vec<u8>),
    Contains(Vec<u8>),
}

/// Parses a SQL LIKE pattern (with `\` escaping) into an exact, prefix (`lit%`),
/// or contains (`%lit%`) literal match. Returns `None` if the pattern contains
/// unescaped `_` or any other `%` placement.
fn parse_simple_like(pattern: &[u8]) -> Option<SimpleLike> {
    let mut leading_pct = false;
    let mut trailing_pct = false;
    let mut literal = Vec::with_capacity(pattern.len());
    let mut i = 0usize;

    while i < pattern.len() {
        match pattern[i] {
            b'\\' => {
                i += 1;
                if i < pattern.len() {
                    literal.push(pattern[i]);
                    i += 1;
                } else {
                    literal.push(b'\\');
                }
            }
            b'_' => return None,
            b'%' => {
                if i == 0 && !leading_pct && literal.is_empty() {
                    leading_pct = true;
                    while i < pattern.len() && pattern[i] == b'%' {
                        i += 1;
                    }
                } else {
                    while i < pattern.len() && pattern[i] == b'%' {
                        i += 1;
                    }
                    if i == pattern.len() {
                        trailing_pct = true;
                    } else {
                        return None;
                    }
                }
            }
            b => {
                literal.push(b);
                i += 1;
            }
        }
    }

    match (leading_pct, trailing_pct) {
        (false, false) => Some(SimpleLike::Exact(literal)),
        (false, true) => Some(SimpleLike::Prefix(literal)),
        (true, true) => Some(SimpleLike::Contains(literal)),
        (true, false) => None, // Suffix (`%lit`) is not supported by OnPair
    }
}

fn encoding_supports_predicate(encoding: Encoding, predicate: &CompressedStringPredicate) -> bool {
    match encoding {
        Encoding::FRSE => true,
        Encoding::FSST => matches!(
            predicate,
            CompressedStringPredicate::Eq(_)
                | CompressedStringPredicate::Ne(_)
                | CompressedStringPredicate::In { .. }
                | CompressedStringPredicate::IsNull
                | CompressedStringPredicate::IsNotNull
        ),
        Encoding::ONPAIR => match predicate {
            CompressedStringPredicate::Eq(_)
            | CompressedStringPredicate::Ne(_)
            | CompressedStringPredicate::In { .. }
            | CompressedStringPredicate::IsNull
            | CompressedStringPredicate::IsNotNull
            | CompressedStringPredicate::Contains {
                case_insensitive: false,
                ..
            } => true,
            CompressedStringPredicate::Like {
                pattern,
                case_insensitive: false,
                ..
            } => parse_simple_like(pattern).is_some(),
            _ => false,
        },
        _ => false,
    }
}

fn negate_bitmap(bitmap: &mut [u64], n: usize, selection_mask: Option<&[u64]>) {
    let n_words = n.div_ceil(64);
    if let Some(mask) = selection_mask {
        for (w, &m) in bitmap.iter_mut().take(n_words).zip(mask.iter()) {
            *w = (!*w) & m;
        }
    } else {
        for w in bitmap.iter_mut().take(n_words) {
            *w = !*w;
        }
    }
    mask_trailing_bits(bitmap, n);
}

fn set_all_bits(bitmap: &mut [u64], n: usize) {
    let n_words = n.div_ceil(64);
    for w in bitmap.iter_mut().take(n_words) {
        *w = u64::MAX;
    }
    mask_trailing_bits(bitmap, n);
}

#[inline]
fn mask_trailing_bits(bitmap: &mut [u64], n: usize) {
    let n_words = n.div_ceil(64);
    let rem = n & 63;
    if rem != 0 && n_words > 0 {
        bitmap[n_words - 1] &= (1u64 << rem) - 1;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch, StringArray, StringViewArray};
    use arrow_schema::{DataType, Field, Schema};

    use super::*;
    use crate::arrow::arrow_reader::{
        ArrowPredicate, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowFilter,
    };
    use crate::arrow::ArrowWriter;
    use crate::file::properties::WriterProperties;

    struct TestStringPredicate {
        projection: ProjectionMask,
        pred: CompressedStringPredicate,
    }

    impl ArrowPredicate for TestStringPredicate {
        fn projection(&self) -> &ProjectionMask {
            &self.projection
        }

        fn evaluate(&mut self, batch: RecordBatch) -> Result<BooleanArray, arrow_schema::ArrowError> {
            let col = batch.column(0);
            let strs: Vec<Option<&str>> = if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
                (0..arr.len())
                    .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
                    .collect()
            } else if let Some(arr) = col.as_any().downcast_ref::<StringViewArray>() {
                (0..arr.len())
                    .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
                    .collect()
            } else {
                unreachable!("unexpected string column type")
            };
            let vals: Vec<Option<bool>> = strs
                .into_iter()
                .map(|opt| match &self.pred {
                    CompressedStringPredicate::Eq(target) => opt.map(|s| s.as_bytes() == target.as_slice()),
                    CompressedStringPredicate::Ne(target) => opt.map(|s| s.as_bytes() != target.as_slice()),
                    CompressedStringPredicate::In { values, negated } => opt.map(|s| {
                        let hit = values.iter().any(|v| v.as_slice() == s.as_bytes());
                        if *negated { !hit } else { hit }
                    }),
                    CompressedStringPredicate::Contains {
                        needle,
                        case_insensitive: false,
                        negated,
                    } => opt.map(|s| {
                        let needle_str = std::str::from_utf8(needle).unwrap();
                        let hit = s.contains(needle_str);
                        if *negated { !hit } else { hit }
                    }),
                    CompressedStringPredicate::Like {
                        pattern,
                        case_insensitive: false,
                        negated,
                    } => opt.map(|s| {
                        let pat = std::str::from_utf8(pattern).unwrap();
                        let hit = if let Some(prefix) = pat.strip_suffix('%') {
                            if let Some(mid) = prefix.strip_prefix('%') {
                                s.contains(mid)
                            } else {
                                s.starts_with(prefix)
                            }
                        } else {
                            s == pat
                        };
                        if *negated { !hit } else { hit }
                    }),
                    CompressedStringPredicate::IsNull => Some(opt.is_none()),
                    CompressedStringPredicate::IsNotNull => Some(opt.is_some()),
                    _ => unreachable!("unused predicate variant in test"),
                })
                .collect();
            Ok(BooleanArray::from(vals))
        }

        fn compressed_string_predicate(&self) -> Option<&CompressedStringPredicate> {
            Some(&self.pred)
        }
    }

    fn write_test_parquet(encoding: Encoding, nullable: bool, as_view: bool) -> Bytes {
        let rows: Vec<Option<String>> = (0..600)
            .map(|i| {
                if nullable && i % 7 == 0 {
                    None
                } else {
                    Some(match i % 5 {
                        0 => format!("https://shop.example.com/item/{i:04}/alpha"),
                        1 => format!("https://blog.example.org/post/{i:04}/beta"),
                        2 => format!("https://docs.example.net/guide/{i:04}/gamma"),
                        3 => String::new(),
                        _ => format!("plain-token-{i:04}-needle-end"),
                    })
                }
            })
            .collect();

        let (dt, array): (DataType, ArrayRef) = if as_view {
            (
                DataType::Utf8View,
                Arc::new(StringViewArray::from(rows)),
            )
        } else {
            (DataType::Utf8, Arc::new(StringArray::from(rows)))
        };
        let schema = Arc::new(Schema::new(vec![Field::new("s", dt, nullable)]));
        let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();

        let props = WriterProperties::builder()
            .set_encoding(encoding)
            .set_data_page_row_count_limit(200)
            .build();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        Bytes::from(buf)
    }

    fn read_filtered(
        bytes: Bytes,
        pred: CompressedStringPredicate,
        encoded_pushdown: bool,
    ) -> Vec<Option<String>> {
        let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(
            bytes,
            ArrowReaderOptions::new(),
        )
        .unwrap();
        let mask = ProjectionMask::roots(builder.parquet_schema(), [0]);
        let filter = RowFilter::new(vec![Box::new(TestStringPredicate {
            projection: mask,
            pred,
        })])
        .with_encoded_pushdown(encoded_pushdown);
        let reader = builder.with_row_filter(filter).build().unwrap();
        let mut out = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            let col = batch.column(0);
            if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
                for i in 0..arr.len() {
                    out.push((!arr.is_null(i)).then(|| arr.value(i).to_string()));
                }
            } else if let Some(arr) = col.as_any().downcast_ref::<StringViewArray>() {
                for i in 0..arr.len() {
                    out.push((!arr.is_null(i)).then(|| arr.value(i).to_string()));
                }
            }
        }
        out
    }

    #[test]
    fn encoded_string_roundtrip_and_pushdown_parity() {
        let predicates = [
            CompressedStringPredicate::Eq(b"https://shop.example.com/item/0005/alpha".to_vec()),
            CompressedStringPredicate::Ne(b"https://shop.example.com/item/0005/alpha".to_vec()),
            CompressedStringPredicate::In {
                values: vec![
                    b"https://shop.example.com/item/0005/alpha".to_vec(),
                    b"".to_vec(),
                    b"nonexistent".to_vec(),
                ],
                negated: false,
            },
            CompressedStringPredicate::Contains {
                needle: b"needle".to_vec(),
                case_insensitive: false,
                negated: false,
            },
            CompressedStringPredicate::Like {
                pattern: b"https://blog.example.org/%".to_vec(),
                case_insensitive: false,
                negated: false,
            },
            CompressedStringPredicate::IsNull,
            CompressedStringPredicate::IsNotNull,
        ];

        for encoding in [Encoding::FRSE, Encoding::FSST, Encoding::ONPAIR] {
            for nullable in [false, true] {
                for as_view in [false, true] {
                    let bytes = write_test_parquet(encoding, nullable, as_view);
                    for pred in &predicates {
                        let with_pushdown = read_filtered(bytes.clone(), pred.clone(), true);
                        let without_pushdown = read_filtered(bytes.clone(), pred.clone(), false);
                        assert_eq!(
                            with_pushdown, without_pushdown,
                            "mismatch for encoding={encoding:?} nullable={nullable} as_view={as_view} pred={pred:?}"
                        );
                    }
                }
            }
        }
    }
}
