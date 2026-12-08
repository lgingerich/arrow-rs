// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! FRSE (Framed Residual String Encoding) encoder for `BYTE_ARRAY` columns.

use bytes::Bytes;
use frse::{ColumnEncoder, EncodeInput};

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
    encoder: ColumnEncoder,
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
            encoder: ColumnEncoder::new(),
        }
    }
}

impl<T: DataType<T = ByteArray>> Encoder<T> for FrseEncoder {
    fn put(&mut self, values: &[ByteArray]) -> Result<()> {
        self.offsets.reserve(values.len());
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
        self.values.len() + self.offsets.len().saturating_sub(1)
    }

    fn flush_buffer(&mut self) -> Result<Bytes> {
        let input = EncodeInput::offsets(&self.values, &self.offsets);
        let block = self
            .encoder
            .encode_with(input, None)
            .map_err(|e| general_err!("FRSE encode error: {e}"))?;
        let bytes = Bytes::from(block.to_bytes());
        self.values.clear();
        self.offsets.clear();
        self.offsets.push(0);
        Ok(bytes)
    }

    fn estimated_memory_size(&self) -> usize {
        self.values.capacity() + self.offsets.capacity() * std::mem::size_of::<i64>()
    }
}
