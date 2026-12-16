// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! FSST (`fsst-rs`) and OnPair (`onpair`) decoders for Parquet `BYTE_ARRAY` columns.

use bytes::Bytes;
use onpair::Dictionary;

use crate::basic::Encoding;
use crate::data_type::{ByteArray, DataType};
use crate::encodings::decoding::Decoder;
use crate::encodings::encoding::fsst_onpair_encoder::{FSST_PAGE_MAGIC, ONPAIR_PAGE_MAGIC};
use crate::errors::{ParquetError, Result};

#[inline]
fn read_u32_le(buf: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > buf.len() {
        return Err(general_err!("Truncated encoded page header"));
    }
    let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

#[inline]
fn read_varint_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err(general_err!("Truncated varint in encoded page"));
        }
        let byte = buf[*pos];
        *pos += 1;
        result |= u32::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 35 {
            return Err(general_err!("Malformed varint in encoded page"));
        }
    }
}

/// Parsed self-describing [`Encoding::FSST`] Parquet page.
pub(crate) struct FsstPage {
    pub(crate) num_rows: usize,
    pub(crate) total_raw: usize,
    pub(crate) n_syms: usize,
    pub(crate) symbols: [fsst::Symbol; 255],
    pub(crate) lengths: [u8; 255],
    pub(crate) comp_offsets: Vec<u32>,
    pub(crate) comp_data: Bytes,
}

impl FsstPage {
    pub(crate) fn open(
        data: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
    ) -> Result<Self> {
        let slice = data.as_ref();
        if slice.len() < 13 || &slice[0..4] != FSST_PAGE_MAGIC {
            return Err(general_err!("Invalid FSST page magic or truncated header"));
        }
        let mut pos = 4usize;
        let num_rows = read_u32_le(slice, &mut pos)? as usize;
        let total_raw = read_u32_le(slice, &mut pos)? as usize;

        if let Some(expected) = num_values {
            if num_rows != expected {
                return Err(general_err!(
                    "Invalid FSST page: expected {expected} values, got {num_rows}"
                ));
            }
        } else if num_rows > num_levels {
            return Err(general_err!(
                "Invalid FSST page: row_count {num_rows} exceeds num_levels {num_levels}"
            ));
        }

        let n_syms = usize::from(slice[pos]);
        pos += 1;
        if n_syms > 255 {
            return Err(general_err!("Invalid FSST page: n_syms > 255"));
        }

        let mut symbols = [fsst::Symbol::ZERO; 255];
        let mut lengths = [0u8; 255];
        let mut comp_offsets = Vec::with_capacity(num_rows + 1);
        comp_offsets.push(0);

        if num_rows == 0 || total_raw == 0 {
            comp_offsets.resize(num_rows + 1, 0);
            return Ok(Self {
                num_rows,
                total_raw,
                n_syms: 0,
                symbols,
                lengths,
                comp_offsets,
                comp_data: Bytes::new(),
            });
        }

        if pos + n_syms > slice.len() {
            return Err(general_err!("Truncated FSST symbol lengths"));
        }
        lengths[..n_syms].copy_from_slice(&slice[pos..pos + n_syms]);
        pos += n_syms;

        for i in 0..n_syms {
            let l = usize::from(lengths[i]);
            if l == 0 || l > 8 || pos + l > slice.len() {
                return Err(general_err!("Invalid FSST symbol entry"));
            }
            let mut raw = [0u8; 8];
            raw[..l].copy_from_slice(&slice[pos..pos + l]);
            symbols[i] = fsst::Symbol::from_slice(&raw);
            pos += l;
        }

        let mut running = 0u32;
        for _ in 0..num_rows {
            let len = read_varint_u32(slice, &mut pos)?;
            running = running
                .checked_add(len)
                .ok_or_else(|| general_err!("FSST compressed offset overflow"))?;
            comp_offsets.push(running);
        }

        let comp_data = data.slice(pos..);
        if comp_data.len() != running as usize {
            return Err(general_err!(
                "Invalid FSST page: payload length {} != {}",
                comp_data.len(),
                running
            ));
        }

        Ok(Self {
            num_rows,
            total_raw,
            n_syms,
            symbols,
            lengths,
            comp_offsets,
            comp_data,
        })
    }

    pub(crate) fn compressor(&self) -> fsst::Compressor {
        fsst::Compressor::rebuild_from(&self.symbols[..self.n_syms], &self.lengths[..self.n_syms])
    }

    pub(crate) fn row_compressed(&self, idx: usize) -> &[u8] {
        let s = self.comp_offsets[idx] as usize;
        let e = self.comp_offsets[idx + 1] as usize;
        &self.comp_data[s..e]
    }

    pub(crate) fn decode_range(
        &self,
        start: usize,
        end: usize,
        out_data: &mut Vec<u8>,
        out_offsets: &mut Vec<u32>,
    ) -> Result<()> {
        out_data.clear();
        out_offsets.clear();
        let count = end - start;
        out_offsets.reserve(count + 1);
        out_offsets.push(0);
        if count == 0 || self.total_raw == 0 {
            out_offsets.resize(count + 1, 0);
            return Ok(());
        }

        let decomp = fsst::Decompressor::new(&self.symbols, &self.lengths);
        // Reserve accurate decoded size + worst-case single-row tail slack so
        // `out_data.reserve(needed)` never triggers a late 2x reallocation + memcpy.
        let comp_span = (self.comp_offsets[end] - self.comp_offsets[start]) as usize;
        let max_row_comp = self.comp_offsets[start..=end]
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);
        let tail_slack = max_row_comp.saturating_mul(8).saturating_add(8);
        let est = if start == 0 && end == self.num_rows {
            self.total_raw
        } else {
            let total_comp = self.comp_data.len().max(1);
            (((comp_span as u64) * (self.total_raw as u64)) / (total_comp as u64)) as usize
        };
        out_data.reserve(est.saturating_add(tail_slack).saturating_add(64));

        for r in start..end {
            let comp = self.row_compressed(r);
            if !comp.is_empty() {
                let needed = decomp.max_decompression_capacity(comp);
                out_data.reserve(needed);
                let cur_len = out_data.len();
                let written = decomp.decompress_into(comp, &mut out_data.spare_capacity_mut()[..needed]);
                // SAFETY: `decompress_into` initialized `written` bytes at `cur_len..cur_len+written`.
                unsafe {
                    out_data.set_len(cur_len + written);
                }
            }
            let off = u32::try_from(out_data.len())
                .map_err(|_| general_err!("FSST decoded page exceeds u32::MAX bytes"))?;
            out_offsets.push(off);
        }
        Ok(())
    }
}

/// Decoder for [`Encoding::FSST`] `BYTE_ARRAY` pages.
pub struct FsstDecoder {
    page: Option<FsstPage>,
    offset: usize,
    offsets_scratch: Vec<u32>,
}

impl Default for FsstDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FsstDecoder {
    /// Creates a new `FsstDecoder`.
    pub fn new() -> Self {
        Self {
            page: None,
            offset: 0,
            offsets_scratch: Vec::new(),
        }
    }
}

impl<T: DataType<T = ByteArray>> Decoder<T> for FsstDecoder {
    fn set_data(&mut self, data: Bytes, num_values: usize) -> Result<()> {
        let page = FsstPage::open(data, num_values, None)?;
        self.page = Some(page);
        self.offset = 0;
        Ok(())
    }

    fn get(&mut self, buffer: &mut [ByteArray]) -> Result<usize> {
        let page = self
            .page
            .as_ref()
            .ok_or_else(|| general_err!("FSST decoder has no data set"))?;
        let to_read = buffer.len().min(page.num_rows - self.offset);
        if to_read == 0 {
            return Ok(0);
        }
        let mut data = Vec::new();
        page.decode_range(self.offset, self.offset + to_read, &mut data, &mut self.offsets_scratch)?;
        let shared = Bytes::from(data);
        for (slot, pair) in buffer[..to_read]
            .iter_mut()
            .zip(self.offsets_scratch.windows(2))
        {
            *slot = ByteArray::from(shared.slice(pair[0] as usize..pair[1] as usize));
        }
        self.offset += to_read;
        Ok(to_read)
    }

    fn values_left(&self) -> usize {
        self.page.as_ref().map_or(0, |p| p.num_rows - self.offset)
    }

    fn encoding(&self) -> Encoding {
        Encoding::FSST
    }

    fn skip(&mut self, num_values: usize) -> Result<usize> {
        let page = self
            .page
            .as_ref()
            .ok_or_else(|| general_err!("FSST decoder has no data set"))?;
        let to_skip = num_values.min(page.num_rows - self.offset);
        self.offset += to_skip;
        Ok(to_skip)
    }
}

/// Parsed self-describing [`Encoding::ONPAIR`] Parquet page.
pub(crate) struct OnPairPage {
    pub(crate) num_rows: usize,
    pub(crate) total_raw: usize,
    pub(crate) dict_bytes: Bytes,
    pub(crate) dict_offsets: Vec<u32>,
    pub(crate) code_offsets: Vec<u32>,
    pub(crate) codes: Vec<onpair::Token>,
    wide: Option<onpair::WideDictionary>,
}

impl OnPairPage {
    pub(crate) fn open(
        data: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
    ) -> Result<Self> {
        let slice = data.as_ref();
        if slice.len() < 24 || &slice[0..4] != ONPAIR_PAGE_MAGIC {
            return Err(general_err!("Invalid OnPair page magic or truncated header"));
        }
        let mut pos = 4usize;
        let num_rows = read_u32_le(slice, &mut pos)? as usize;
        let total_raw = read_u32_le(slice, &mut pos)? as usize;
        let dict_len = read_u32_le(slice, &mut pos)? as usize;
        let dict_bytes_len = read_u32_le(slice, &mut pos)? as usize;
        let num_codes = read_u32_le(slice, &mut pos)? as usize;

        if let Some(expected) = num_values {
            if num_rows != expected {
                return Err(general_err!(
                    "Invalid OnPair page: expected {expected} values, got {num_rows}"
                ));
            }
        } else if num_rows > num_levels {
            return Err(general_err!(
                "Invalid OnPair page: row_count {num_rows} exceeds num_levels {num_levels}"
            ));
        }

        if num_rows == 0 || total_raw == 0 {
            return Ok(Self {
                num_rows,
                total_raw,
                dict_bytes: Bytes::new(),
                dict_offsets: vec![0],
                code_offsets: vec![0; num_rows + 1],
                codes: Vec::new(),
                wide: None,
            });
        }

        if pos + dict_len + dict_bytes_len > slice.len() {
            return Err(general_err!("Truncated OnPair dictionary"));
        }
        let mut dict_offsets = Vec::with_capacity(dict_len + 1);
        dict_offsets.push(0);
        let mut d_off = 0u32;
        for &l in &slice[pos..pos + dict_len] {
            d_off = d_off
                .checked_add(u32::from(l))
                .ok_or_else(|| general_err!("OnPair dict offset overflow"))?;
            dict_offsets.push(d_off);
        }
        pos += dict_len;
        // `dict.bytes()` includes trailing SIMD read-padding past `d_off`
        // (verified below by `CompactDictionaryView::validate`).
        if (d_off as usize) > dict_bytes_len {
            return Err(general_err!("OnPair dict byte length mismatch"));
        }
        let dict_bytes = data.slice(pos..pos + dict_bytes_len);
        pos += dict_bytes_len;

        let mut code_offsets = Vec::with_capacity(num_rows + 1);
        code_offsets.push(0);
        let mut c_off = 0u32;
        for _ in 0..num_rows {
            let n = read_varint_u32(slice, &mut pos)?;
            c_off = c_off
                .checked_add(n)
                .ok_or_else(|| general_err!("OnPair code offset overflow"))?;
            code_offsets.push(c_off);
        }
        if c_off as usize != num_codes || pos + num_codes * 2 != slice.len() {
            return Err(general_err!("Invalid OnPair code stream length"));
        }
        let mut codes = Vec::with_capacity(num_codes);
        for chunk in slice[pos..].chunks_exact(2) {
            codes.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }

        // Validate dictionary invariants once on open.
        onpair::CompactDictionaryView::validate(&dict_bytes, &dict_offsets)
            .map_err(|e| general_err!("Invalid OnPair dictionary: {e}"))?;

        Ok(Self {
            num_rows,
            total_raw,
            dict_bytes,
            dict_offsets,
            code_offsets,
            codes,
            wide: None,
        })
    }

    pub(crate) fn column_view(&self) -> Result<onpair::ColumnView<'_, u32>> {
        let dict = onpair::CompactDictionaryView::validate(&self.dict_bytes, &self.dict_offsets)
            .map_err(|e| general_err!("Invalid OnPair dictionary: {e}"))?;
        Ok(onpair::ColumnView {
            dict,
            codes: &self.codes,
            row_offsets: &self.code_offsets,
        })
    }

    pub(crate) fn decode_range(
        &mut self,
        start: usize,
        end: usize,
        out_data: &mut Vec<u8>,
        out_offsets: &mut Vec<u32>,
    ) -> Result<()> {
        out_data.clear();
        out_offsets.clear();
        let count = end - start;
        out_offsets.reserve(count + 1);
        out_offsets.push(0);
        if count == 0 || self.total_raw == 0 {
            out_offsets.resize(count + 1, 0);
            return Ok(());
        }

        if self.wide.is_none() {
            let dict =
                onpair::CompactDictionaryView::validate(&self.dict_bytes, &self.dict_offsets)
                    .map_err(|e| general_err!("Invalid OnPair dictionary: {e}"))?;
            self.wide = Some(dict.to_wide());
        }
        let wide = self.wide.as_ref().unwrap().as_view();

        let total_codes = (self.code_offsets[end] - self.code_offsets[start]) as usize;
        let max_row_codes = self.code_offsets[start..=end]
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);
        let tail_slack = max_row_codes.saturating_mul(onpair::MAX_TOKEN_SIZE);
        let est = if start == 0 && end == self.num_rows {
            self.total_raw
        } else {
            let all_codes = self.codes.len().max(1);
            (((total_codes as u64) * (self.total_raw as u64)) / (all_codes as u64)) as usize
        };
        out_data.reserve(est.saturating_add(tail_slack).saturating_add(64));

        for r in start..end {
            let cs = self.code_offsets[r] as usize;
            let ce = self.code_offsets[r + 1] as usize;
            let row_codes = &self.codes[cs..ce];
            if !row_codes.is_empty() {
                let needed = row_codes
                    .len()
                    .checked_mul(onpair::MAX_TOKEN_SIZE)
                    .ok_or_else(|| general_err!("OnPair row decoded capacity overflow"))?;
                out_data.reserve(needed);
                let cur_len = out_data.len();
                let written = onpair::decompress_into(
                    row_codes,
                    wide,
                    &mut out_data.spare_capacity_mut()[..needed],
                )
                .map_err(|e| general_err!("OnPair decode error: {e}"))?
                .len();
                // SAFETY: `decompress_into` initialized `written` bytes at `cur_len..cur_len+written`.
                unsafe {
                    out_data.set_len(cur_len + written);
                }
            }
            let off = u32::try_from(out_data.len())
                .map_err(|_| general_err!("OnPair decoded page exceeds u32::MAX bytes"))?;
            out_offsets.push(off);
        }
        Ok(())
    }
}

/// Decoder for [`Encoding::ONPAIR`] `BYTE_ARRAY` pages.
pub struct OnPairDecoder {
    page: Option<OnPairPage>,
    offset: usize,
    offsets_scratch: Vec<u32>,
}

impl Default for OnPairDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OnPairDecoder {
    /// Creates a new `OnPairDecoder`.
    pub fn new() -> Self {
        Self {
            page: None,
            offset: 0,
            offsets_scratch: Vec::new(),
        }
    }
}

impl<T: DataType<T = ByteArray>> Decoder<T> for OnPairDecoder {
    fn set_data(&mut self, data: Bytes, num_values: usize) -> Result<()> {
        let page = OnPairPage::open(data, num_values, None)?;
        self.page = Some(page);
        self.offset = 0;
        Ok(())
    }

    fn get(&mut self, buffer: &mut [ByteArray]) -> Result<usize> {
        let page = self
            .page
            .as_mut()
            .ok_or_else(|| general_err!("OnPair decoder has no data set"))?;
        let to_read = buffer.len().min(page.num_rows - self.offset);
        if to_read == 0 {
            return Ok(0);
        }
        let mut data = Vec::new();
        page.decode_range(self.offset, self.offset + to_read, &mut data, &mut self.offsets_scratch)?;
        let shared = Bytes::from(data);
        for (slot, pair) in buffer[..to_read]
            .iter_mut()
            .zip(self.offsets_scratch.windows(2))
        {
            *slot = ByteArray::from(shared.slice(pair[0] as usize..pair[1] as usize));
        }
        self.offset += to_read;
        Ok(to_read)
    }

    fn values_left(&self) -> usize {
        self.page.as_ref().map_or(0, |p| p.num_rows - self.offset)
    }

    fn encoding(&self) -> Encoding {
        Encoding::ONPAIR
    }

    fn skip(&mut self, num_values: usize) -> Result<usize> {
        let page = self
            .page
            .as_ref()
            .ok_or_else(|| general_err!("OnPair decoder has no data set"))?;
        let to_skip = num_values.min(page.num_rows - self.offset);
        self.offset += to_skip;
        Ok(to_skip)
    }
}
