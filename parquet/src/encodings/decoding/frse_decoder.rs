// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! FRSE (Framed Residual String Encoding) decoder for `BYTE_ARRAY` columns.

use bytes::Bytes;
use frse::{DecodeOptions, FrseBlock};

use crate::basic::Encoding;
use crate::data_type::{ByteArray, DataType};
use crate::encodings::decoding::Decoder;
use crate::errors::{ParquetError, Result};

/// Opens and validates an FRSE-encoded Parquet page against its expected row count.
pub(crate) fn open_frse_page(
    data: &[u8],
    num_levels: usize,
    num_values: Option<usize>,
) -> Result<FrseBlock> {
    let max_rows = num_values.unwrap_or(num_levels);
    let rows_max = u32::try_from(max_rows).unwrap_or(u32::MAX);
    let options = DecodeOptions::new().with_rows_max(rows_max);
    let block =
        FrseBlock::from_bytes(data, &options).map_err(|e| general_err!("Invalid FRSE page: {e}"))?;
    let row_count = block.row_count() as usize;
    if let Some(expected) = num_values {
        if row_count != expected {
            return Err(general_err!(
                "Invalid FRSE page: expected {} values, got {}",
                expected,
                row_count
            ));
        }
    } else if row_count > num_levels {
        return Err(general_err!(
            "Invalid FRSE page: block row_count {} exceeds num_levels {}",
            row_count,
            num_levels
        ));
    }
    Ok(block)
}

/// Decoder for [`Encoding::FRSE`] `BYTE_ARRAY` pages.
pub struct FrseDecoder {
    block: Option<FrseBlock>,
    offset: usize,
    num_values: usize,
    offsets_scratch: Vec<u32>,
}

impl Default for FrseDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrseDecoder {
    /// Creates a new `FrseDecoder`.
    pub fn new() -> Self {
        Self {
            block: None,
            offset: 0,
            num_values: 0,
            offsets_scratch: Vec::new(),
        }
    }
}

impl<T: DataType<T = ByteArray>> Decoder<T> for FrseDecoder {
    fn set_data(&mut self, data: Bytes, num_values: usize) -> Result<()> {
        let block = open_frse_page(&data, num_values, None)?;
        let row_count = block.row_count() as usize;
        self.block = Some(block);
        self.offset = 0;
        self.num_values = row_count;
        Ok(())
    }

    fn get(&mut self, buffer: &mut [ByteArray]) -> Result<usize> {
        let to_read = buffer.len().min(self.num_values - self.offset);
        if to_read == 0 {
            return Ok(0);
        }

        let block = self
            .block
            .as_ref()
            .ok_or_else(|| general_err!("FRSE decoder has no data set"))?;
        let start = u32::try_from(self.offset)
            .map_err(|_| general_err!("Invalid FRSE page: row offset overflow"))?;
        let end = u32::try_from(self.offset + to_read)
            .map_err(|_| general_err!("Invalid FRSE page: row offset overflow"))?;

        let mut data = Vec::new();
        block
            .decode()
            .range(start..end, &mut data, &mut self.offsets_scratch)
            .map_err(|e| general_err!("FRSE decode error: {e}"))?;

        let shared = Bytes::from(data);
        for (slot, pair) in buffer[..to_read]
            .iter_mut()
            .zip(self.offsets_scratch.windows(2))
        {
            let start_byte = pair[0] as usize;
            let end_byte = pair[1] as usize;
            *slot = ByteArray::from(shared.slice(start_byte..end_byte));
        }
        self.offset += to_read;
        Ok(to_read)
    }

    fn values_left(&self) -> usize {
        self.num_values - self.offset
    }

    fn encoding(&self) -> Encoding {
        Encoding::FRSE
    }

    fn skip(&mut self, num_values: usize) -> Result<usize> {
        let to_skip = num_values.min(self.num_values - self.offset);
        self.offset += to_skip;
        Ok(to_skip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data_type::ByteArrayType;
    use crate::encodings::encoding::{Encoder, FrseEncoder};

    fn roundtrip_values(values: &[&[u8]], batch_sizes: &[usize]) {
        let input: Vec<ByteArray> = values.iter().map(|v| ByteArray::from(*v)).collect();
        let mut encoder = FrseEncoder::new();
        assert_eq!(
            <FrseEncoder as Encoder<ByteArrayType>>::encoding(&encoder),
            Encoding::FRSE
        );
        <FrseEncoder as Encoder<ByteArrayType>>::put(&mut encoder, &input).unwrap();
        let encoded = <FrseEncoder as Encoder<ByteArrayType>>::flush_buffer(&mut encoder).unwrap();

        let mut decoder = FrseDecoder::new();
        assert_eq!(
            <FrseDecoder as Decoder<ByteArrayType>>::encoding(&decoder),
            Encoding::FRSE
        );
        <FrseDecoder as Decoder<ByteArrayType>>::set_data(&mut decoder, encoded, input.len())
            .unwrap();
        assert_eq!(
            <FrseDecoder as Decoder<ByteArrayType>>::values_left(&decoder),
            input.len()
        );

        let mut decoded = Vec::new();
        let mut batch_idx = 0;
        while <FrseDecoder as Decoder<ByteArrayType>>::values_left(&decoder) > 0 {
            let batch_size = batch_sizes[batch_idx % batch_sizes.len()];
            batch_idx += 1;
            let mut buf = vec![ByteArray::default(); batch_size];
            let read =
                <FrseDecoder as Decoder<ByteArrayType>>::get(&mut decoder, &mut buf).unwrap();
            decoded.extend_from_slice(&buf[..read]);
        }
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_frse_roundtrip_modes_and_batches() {
        // Low-cardinality (WholeDictionary)
        let low_card: Vec<&[u8]> = (0..128)
            .map(|i| match i % 4 {
                0 => b"US".as_slice(),
                1 => b"DE".as_slice(),
                2 => b"CA".as_slice(),
                _ => b"JP".as_slice(),
            })
            .collect();
        roundtrip_values(&low_card, &[1, 7, 32, 100]);

        // Shared prefixes (PrefixDictionary / Stride8Prefix)
        let urls: Vec<String> = (0..128)
            .map(|i| format!("https://shop.example.com/products/item-{i:06}"))
            .collect();
        let url_slices: Vec<&[u8]> = urls.iter().map(String::as_bytes).collect();
        roundtrip_values(&url_slices, &[13, 64]);

        // UUID / hex-like (Radix)
        let uuids: Vec<String> = (0..128)
            .map(|i| format!("{i:08x}-7b4d-4e21-9a0c-5d8e{i:08x}"))
            .collect();
        let uuid_slices: Vec<&[u8]> = uuids.iter().map(String::as_bytes).collect();
        roundtrip_values(&uuid_slices, &[16]);

        // Empty strings & mixed binary
        let mixed: Vec<&[u8]> = vec![b"", b"a", b"", b"\x00\xff\xfe\x01", b"hello world", b""];
        roundtrip_values(&mixed, &[2, 3]);
    }

    #[test]
    fn test_frse_empty_page() {
        roundtrip_values(&[], &[16]);
    }

    #[test]
    fn test_frse_skip_and_multi_page_reuse() {
        let mut encoder = FrseEncoder::new();
        let mut decoder = FrseDecoder::new();

        for page in 0..3 {
            let values: Vec<ByteArray> = (0..50)
                .map(|i| ByteArray::from(format!("page-{page}-row-{i:03}").into_bytes()))
                .collect();
            <FrseEncoder as Encoder<ByteArrayType>>::put(&mut encoder, &values).unwrap();
            let encoded =
                <FrseEncoder as Encoder<ByteArrayType>>::flush_buffer(&mut encoder).unwrap();

            // Simulate V1 where num_values passed to set_data is an upper bound (num_levels > row_count)
            <FrseDecoder as Decoder<ByteArrayType>>::set_data(
                &mut decoder,
                encoded,
                values.len() + 10,
            )
            .unwrap();
            assert_eq!(
                <FrseDecoder as Decoder<ByteArrayType>>::values_left(&decoder),
                50
            );

            assert_eq!(
                <FrseDecoder as Decoder<ByteArrayType>>::skip(&mut decoder, 10).unwrap(),
                10
            );
            let mut buf = vec![ByteArray::default(); 5];
            assert_eq!(
                <FrseDecoder as Decoder<ByteArrayType>>::get(&mut decoder, &mut buf).unwrap(),
                5
            );
            assert_eq!(buf, values[10..15]);

            // Skip past the end clamps to remaining
            assert_eq!(
                <FrseDecoder as Decoder<ByteArrayType>>::skip(&mut decoder, 100).unwrap(),
                35
            );
            assert_eq!(
                <FrseDecoder as Decoder<ByteArrayType>>::values_left(&decoder),
                0
            );
            assert_eq!(
                <FrseDecoder as Decoder<ByteArrayType>>::get(&mut decoder, &mut buf).unwrap(),
                0
            );
        }
    }

    #[test]
    fn test_frse_invalid_pages() {
        let mut decoder = FrseDecoder::new();

        // Corrupt bytes
        let err = <FrseDecoder as Decoder<ByteArrayType>>::set_data(
            &mut decoder,
            Bytes::from_static(b"not-a-valid-frse-block"),
            10,
        )
        .unwrap_err();
        assert!(err.to_string().contains("Invalid FRSE page"), "{err}");

        // Block row_count exceeds page num_values
        let mut encoder = FrseEncoder::new();
        let values = vec![
            ByteArray::from("a"),
            ByteArray::from("b"),
            ByteArray::from("c"),
        ];
        <FrseEncoder as Encoder<ByteArrayType>>::put(&mut encoder, &values).unwrap();
        let encoded = <FrseEncoder as Encoder<ByteArrayType>>::flush_buffer(&mut encoder).unwrap();
        let err = <FrseDecoder as Decoder<ByteArrayType>>::set_data(&mut decoder, encoded, 2)
            .unwrap_err();
        assert!(err.to_string().contains("Invalid FRSE page"), "{err}");
    }
}
