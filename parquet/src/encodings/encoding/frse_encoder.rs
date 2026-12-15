// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! FRSE (Framed Residual String Encoding) encoder for `BYTE_ARRAY` columns.

use bytes::Bytes;
use frse::{EncodeInput, FrseEncoder as FrsePageEncoder};

use crate::basic::Encoding;
use crate::data_type::{ByteArray, DataType};
use crate::encodings::encoding::Encoder;
use crate::errors::{ParquetError, Result};

/// Encoder for [`Encoding::FRSE`] `BYTE_ARRAY` pages.
///
/// Buffers values for the current page in flat byte/offset arrays and encodes
/// them into a self-describing FRSE block when [`Encoder::flush_buffer`] is called.
pub struct FrseEncoder {
    values: Vec<u8>,
    offsets: Vec<i64>,
    encoder: FrsePageEncoder,
    last_compression_ratio: Option<f64>,
}

impl Default for FrseEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrseEncoder {
    /// Creates a new `FrseEncoder` with default FRSE codec settings.
    pub fn new() -> Self {
        Self {
            values: Vec::new(),
            offsets: vec![0],
            encoder: FrsePageEncoder::new(),
            last_compression_ratio: None,
        }
    }

    pub(crate) fn reserve(&mut self, additional_bytes: usize, additional_values: usize) {
        self.values.reserve(additional_bytes);
        self.offsets.reserve(additional_values);
    }

    pub(crate) fn push_bytes(&mut self, value: &[u8]) {
        self.values.extend_from_slice(value);
        self.offsets.push(self.values.len() as i64);
    }

    pub(crate) fn estimated_encoded_size(&self) -> usize {
        let raw = self.values.len() + self.offsets.len().saturating_sub(1);
        let ratio = self.last_compression_ratio.unwrap_or(1.0).clamp(0.15, 1.0);
        ((raw as f64) * ratio).ceil() as usize
    }

    pub(crate) fn flush_vec(&mut self) -> Result<Vec<u8>> {
        let raw = self.values.len() + self.offsets.len().saturating_sub(1);
        let input = EncodeInput::offsets(&self.values, &self.offsets);
        let buf = self
            .encoder
            .encode(input)
            .map_err(|e| general_err!("FRSE encode error: {e}"))?;
        let out = buf.into_inner();
        if raw > 0 {
            self.last_compression_ratio = Some((out.len() as f64) / (raw as f64));
        }
        self.values.clear();
        self.offsets.clear();
        self.offsets.push(0);
        Ok(out)
    }
}

impl<T: DataType<T = ByteArray>> Encoder<T> for FrseEncoder {
    fn put(&mut self, values: &[ByteArray]) -> Result<()> {
        let additional: usize = values.iter().map(ByteArray::len).sum();
        self.reserve(additional, values.len());
        for value in values {
            self.values.extend_from_slice(value.data());
            let offset = i64::try_from(self.values.len())
                .map_err(|_| general_err!("FRSE page byte length exceeds i64::MAX"))?;
            self.offsets.push(offset);
        }
        Ok(())
    }

    fn encoding(&self) -> Encoding {
        Encoding::FRSE
    }

    fn estimated_data_encoded_size(&self) -> usize {
        self.estimated_encoded_size()
    }

    fn flush_buffer(&mut self) -> Result<Bytes> {
        self.flush_vec().map(Bytes::from)
    }

    fn estimated_memory_size(&self) -> usize {
        self.values.capacity() + self.offsets.capacity() * std::mem::size_of::<i64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data_type::ByteArrayType;

    #[test]
    fn test_frse_encoder_estimated_size_scales_after_first_page() {
        let mut encoder = FrseEncoder::new();
        let values: Vec<ByteArray> = (0..512)
            .map(|i| {
                ByteArray::from(
                    format!("https://shop.example.com/category/electronics/products/item-{i:06}")
                        .into_bytes(),
                )
            })
            .collect();

        <FrseEncoder as Encoder<ByteArrayType>>::put(&mut encoder, &values).unwrap();
        let page1_est =
            <FrseEncoder as Encoder<ByteArrayType>>::estimated_data_encoded_size(&encoder);
        let raw_bytes: usize = values.iter().map(ByteArray::len).sum();
        assert_eq!(page1_est, raw_bytes + values.len());
        <FrseEncoder as Encoder<ByteArrayType>>::flush_buffer(&mut encoder).unwrap();

        <FrseEncoder as Encoder<ByteArrayType>>::put(&mut encoder, &values).unwrap();
        let page2_est =
            <FrseEncoder as Encoder<ByteArrayType>>::estimated_data_encoded_size(&encoder);
        assert!(
            page2_est < page1_est / 2,
            "expected page 2 estimate ({page2_est}) to scale with compression ratio vs page 1 ({page1_est})"
        );
        assert!(
            page2_est >= ((page1_est as f64) * 0.15).floor() as usize,
            "expected page 2 estimate ({page2_est}) to respect 0.15 floor"
        );
    }
}
