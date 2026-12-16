// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! FSST (`fsst-rs`) and OnPair (`onpair`) encoders for Parquet `BYTE_ARRAY` columns.

use bytes::Bytes;

use crate::basic::Encoding;
use crate::data_type::{ByteArray, DataType};
use crate::encodings::encoding::Encoder;
use crate::errors::{ParquetError, Result};

pub(crate) const FSST_PAGE_MAGIC: &[u8; 4] = b"FSST";
pub(crate) const ONPAIR_PAGE_MAGIC: &[u8; 4] = b"ONPR";

#[inline]
fn write_varint_u32(mut v: u32, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Encoder for [`Encoding::FSST`] `BYTE_ARRAY` pages backed by `fsst-rs`.
pub struct FsstEncoder {
    values: Vec<u8>,
    offsets: Vec<u32>,
    last_compression_ratio: Option<f64>,
}

impl Default for FsstEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FsstEncoder {
    /// Creates a new `FsstEncoder`.
    pub fn new() -> Self {
        Self {
            values: Vec::new(),
            offsets: vec![0],
            last_compression_ratio: None,
        }
    }

    pub(crate) fn reserve(&mut self, additional_bytes: usize, additional_values: usize) {
        self.values.reserve(additional_bytes);
        self.offsets.reserve(additional_values);
    }

    pub(crate) fn push_bytes(&mut self, value: &[u8]) {
        self.values.extend_from_slice(value);
        self.offsets.push(self.values.len() as u32);
    }

    pub(crate) fn estimated_encoded_size(&self) -> usize {
        let raw = self.values.len() + self.offsets.len().saturating_sub(1);
        let ratio = self.last_compression_ratio.unwrap_or(1.0).clamp(0.15, 1.0);
        ((raw as f64) * ratio).ceil() as usize
    }

    pub(crate) fn flush_vec(&mut self) -> Result<Vec<u8>> {
        let num_rows = self.offsets.len() - 1;
        let total_raw = self.values.len();
        let raw_est = total_raw + num_rows;

        let num_rows_u32 = u32::try_from(num_rows)
            .map_err(|_| general_err!("FSST page row count exceeds u32::MAX"))?;
        let total_raw_u32 = u32::try_from(total_raw)
            .map_err(|_| general_err!("FSST page raw bytes exceed u32::MAX"))?;

        let mut out = Vec::with_capacity(16 + total_raw / 2 + num_rows);
        out.extend_from_slice(FSST_PAGE_MAGIC);
        out.extend_from_slice(&num_rows_u32.to_le_bytes());
        out.extend_from_slice(&total_raw_u32.to_le_bytes());

        if num_rows == 0 || total_raw == 0 {
            out.push(0); // n_syms = 0
        } else {
            let slices: Vec<&[u8]> = self
                .offsets
                .windows(2)
                .map(|w| &self.values[w[0] as usize..w[1] as usize])
                .collect();
            let compressor = fsst::Compressor::train(&slices);
            let syms = compressor.symbol_table();
            let lens = compressor.symbol_lengths();
            let n_syms = syms.len();
            out.push(n_syms as u8);
            out.extend_from_slice(&lens[..n_syms]);
            for (&sym, &len) in syms.iter().zip(lens.iter()) {
                let raw_sym = sym.to_u64().to_le_bytes();
                out.extend_from_slice(&raw_sym[..len as usize]);
            }

            let compressed_rows = compressor.compress_bulk(&slices);
            for row in &compressed_rows {
                let row_len = u32::try_from(row.len())
                    .map_err(|_| general_err!("FSST compressed row exceeds u32::MAX"))?;
                write_varint_u32(row_len, &mut out);
            }
            for row in &compressed_rows {
                out.extend_from_slice(row);
            }
        }

        if raw_est > 0 {
            self.last_compression_ratio = Some((out.len() as f64) / (raw_est as f64));
        }
        self.values.clear();
        self.offsets.clear();
        self.offsets.push(0);
        Ok(out)
    }
}

impl<T: DataType<T = ByteArray>> Encoder<T> for FsstEncoder {
    fn put(&mut self, values: &[ByteArray]) -> Result<()> {
        let extra_bytes: usize = values.iter().map(|v| v.len()).sum();
        self.reserve(extra_bytes, values.len());
        for value in values {
            self.push_bytes(value.data());
        }
        Ok(())
    }

    fn encoding(&self) -> Encoding {
        Encoding::FSST
    }

    fn estimated_data_encoded_size(&self) -> usize {
        self.estimated_encoded_size()
    }

    fn flush_buffer(&mut self) -> Result<Bytes> {
        Ok(Bytes::from(self.flush_vec()?))
    }

    fn estimated_memory_size(&self) -> usize {
        self.values.capacity() + self.offsets.capacity() * size_of::<u32>()
    }
}

/// Encoder for [`Encoding::ONPAIR`] `BYTE_ARRAY` pages backed by `onpair`.
pub struct OnPairEncoder {
    values: Vec<u8>,
    offsets: Vec<u32>,
    last_compression_ratio: Option<f64>,
}

impl Default for OnPairEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OnPairEncoder {
    /// Creates a new `OnPairEncoder`.
    pub fn new() -> Self {
        Self {
            values: Vec::new(),
            offsets: vec![0],
            last_compression_ratio: None,
        }
    }

    pub(crate) fn reserve(&mut self, additional_bytes: usize, additional_values: usize) {
        self.values.reserve(additional_bytes);
        self.offsets.reserve(additional_values);
    }

    pub(crate) fn push_bytes(&mut self, value: &[u8]) {
        self.values.extend_from_slice(value);
        self.offsets.push(self.values.len() as u32);
    }

    pub(crate) fn estimated_encoded_size(&self) -> usize {
        let raw = self.values.len() + self.offsets.len().saturating_sub(1);
        let ratio = self.last_compression_ratio.unwrap_or(1.0).clamp(0.15, 1.0);
        ((raw as f64) * ratio).ceil() as usize
    }

    pub(crate) fn flush_vec(&mut self) -> Result<Vec<u8>> {
        let num_rows = self.offsets.len() - 1;
        let total_raw = self.values.len();
        let raw_est = total_raw + num_rows;

        let num_rows_u32 = u32::try_from(num_rows)
            .map_err(|_| general_err!("OnPair page row count exceeds u32::MAX"))?;
        let total_raw_u32 = u32::try_from(total_raw)
            .map_err(|_| general_err!("OnPair page raw bytes exceed u32::MAX"))?;

        let mut out = Vec::with_capacity(24 + total_raw / 2 + num_rows);
        out.extend_from_slice(ONPAIR_PAGE_MAGIC);
        out.extend_from_slice(&num_rows_u32.to_le_bytes());
        out.extend_from_slice(&total_raw_u32.to_le_bytes());

        if num_rows == 0 || total_raw == 0 {
            out.extend_from_slice(&0u32.to_le_bytes()); // dict_len
            out.extend_from_slice(&0u32.to_le_bytes()); // dict_bytes_len
            out.extend_from_slice(&0u32.to_le_bytes()); // num_codes
        } else {
            let col = onpair::Column::compress(&self.values, &self.offsets, onpair::DEFAULT_CONFIG)
                .map_err(|e| general_err!("OnPair encode error: {e}"))?;
            let (dict, codes, code_offsets) = col.into_raw();
            let dict_bytes = dict.bytes();
            let dict_offsets = dict.offsets();
            let dict_len = u32::try_from(dict_offsets.len().saturating_sub(1))
                .map_err(|_| general_err!("OnPair dict length exceeds u32::MAX"))?;
            let dict_bytes_len = u32::try_from(dict_bytes.len())
                .map_err(|_| general_err!("OnPair dict bytes exceed u32::MAX"))?;
            let num_codes = u32::try_from(codes.len())
                .map_err(|_| general_err!("OnPair code count exceeds u32::MAX"))?;

            out.extend_from_slice(&dict_len.to_le_bytes());
            out.extend_from_slice(&dict_bytes_len.to_le_bytes());
            out.extend_from_slice(&num_codes.to_le_bytes());

            for w in dict_offsets.windows(2) {
                let len = w[1] - w[0];
                out.push(
                    u8::try_from(len)
                        .map_err(|_| general_err!("OnPair token length exceeds u8::MAX"))?,
                );
            }
            out.extend_from_slice(dict_bytes);

            for w in code_offsets.windows(2) {
                write_varint_u32(w[1] - w[0], &mut out);
            }
            out.reserve(codes.len() * 2);
            for code in codes {
                out.extend_from_slice(&code.to_le_bytes());
            }
        }

        if raw_est > 0 {
            self.last_compression_ratio = Some((out.len() as f64) / (raw_est as f64));
        }
        self.values.clear();
        self.offsets.clear();
        self.offsets.push(0);
        Ok(out)
    }
}

impl<T: DataType<T = ByteArray>> Encoder<T> for OnPairEncoder {
    fn put(&mut self, values: &[ByteArray]) -> Result<()> {
        let extra_bytes: usize = values.iter().map(|v| v.len()).sum();
        self.reserve(extra_bytes, values.len());
        for value in values {
            self.push_bytes(value.data());
        }
        Ok(())
    }

    fn encoding(&self) -> Encoding {
        Encoding::ONPAIR
    }

    fn estimated_data_encoded_size(&self) -> usize {
        self.estimated_encoded_size()
    }

    fn flush_buffer(&mut self) -> Result<Bytes> {
        Ok(Bytes::from(self.flush_vec()?))
    }

    fn estimated_memory_size(&self) -> usize {
        self.values.capacity() + self.offsets.capacity() * size_of::<u32>()
    }
}
