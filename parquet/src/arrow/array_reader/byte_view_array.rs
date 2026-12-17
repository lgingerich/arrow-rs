// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::arrow::array_reader::{ArrayReader, read_records, skip_records};
use crate::arrow::buffer::view_buffer::ViewBuffer;
use crate::arrow::decoder::{DeltaByteArrayDecoder, DictIndexDecoder};
use crate::arrow::record_reader::GenericRecordReader;
use crate::arrow::schema::parquet_to_arrow_field;
use crate::basic::{ConvertedType, Encoding};
use crate::column::page::PageIterator;
use crate::column::reader::decoder::ColumnValueDecoder;
use crate::data_type::Int32Type;
use crate::encodings::decoding::{Decoder, DeltaBitPackDecoder};
use crate::errors::{ParquetError, Result};
use crate::schema::types::ColumnDescPtr;
use crate::util::utf8::{check_utf8_value_start, check_valid_utf8};
use arrow_array::{ArrayRef, builder::make_view};
use arrow_buffer::Buffer;
use arrow_data::ByteView;
use arrow_schema::DataType as ArrowType;
use bytes::Bytes;
use std::any::Any;

/// Returns an [`ArrayReader`] that decodes the provided byte array column to view types.
///
/// `batch_size` is a hint used to pre-allocate internal buffers and avoid
/// reallocations when reading the first batch. It is not a hard capacity
/// contract: with selective null padding (`padding_threshold`), value buffers
/// are sized from the number of values actually decoded.
pub fn make_byte_view_array_reader(
    pages: Box<dyn PageIterator>,
    column_desc: ColumnDescPtr,
    arrow_type: Option<ArrowType>,
    batch_size: usize,
    padding_threshold: Option<i16>,
) -> Result<Box<dyn ArrayReader>> {
    // Check if Arrow type is specified, else create it from Parquet type
    let data_type = match arrow_type {
        Some(t) => t,
        None => match parquet_to_arrow_field(column_desc.as_ref())?.data_type() {
            ArrowType::Utf8 | ArrowType::Utf8View => ArrowType::Utf8View,
            _ => ArrowType::BinaryView,
        },
    };

    // A supplied schema can read an unannotated `BYTE_ARRAY` column as a string.
    let validate_utf8 = matches!(data_type, ArrowType::Utf8View);

    match data_type {
        ArrowType::BinaryView | ArrowType::Utf8View => {
            let mut reader = GenericRecordReader::new(column_desc, batch_size);
            if let Some(threshold) = padding_threshold {
                reader.set_padding_threshold(threshold);
            }
            reader.set_validate_utf8(validate_utf8);
            Ok(Box::new(ByteViewArrayReader::new(pages, data_type, reader)))
        }

        _ => Err(general_err!(
            "invalid data type for byte array reader read to view type - {}",
            data_type
        )),
    }
}

/// An [`ArrayReader`] for variable length byte arrays
struct ByteViewArrayReader {
    data_type: ArrowType,
    pages: Box<dyn PageIterator>,
    def_levels_buffer: Option<Vec<i16>>,
    rep_levels_buffer: Option<Vec<i16>>,
    record_reader: GenericRecordReader<ViewBuffer, ByteViewArrayColumnValueDecoder>,
}

impl ByteViewArrayReader {
    fn new(
        pages: Box<dyn PageIterator>,
        data_type: ArrowType,
        record_reader: GenericRecordReader<ViewBuffer, ByteViewArrayColumnValueDecoder>,
    ) -> Self {
        Self {
            data_type,
            pages,
            def_levels_buffer: None,
            rep_levels_buffer: None,
            record_reader,
        }
    }
}

impl ArrayReader for ByteViewArrayReader {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn get_data_type(&self) -> &ArrowType {
        &self.data_type
    }

    fn read_records(&mut self, batch_size: usize) -> Result<usize> {
        read_records(&mut self.record_reader, self.pages.as_mut(), batch_size)
    }

    fn consume_batch(&mut self) -> Result<ArrayRef> {
        let buffer = self.record_reader.consume_record_data();
        let null_buffer = self.record_reader.consume_compact_bitmap();
        self.def_levels_buffer = self.record_reader.consume_def_levels();
        self.rep_levels_buffer = self.record_reader.consume_rep_levels();
        self.record_reader.reset();

        let array = buffer.into_array(null_buffer, &self.data_type);

        Ok(array)
    }

    fn skip_records(&mut self, num_records: usize) -> Result<usize> {
        skip_records(&mut self.record_reader, self.pages.as_mut(), num_records)
    }

    fn get_def_levels(&self) -> Option<&[i16]> {
        self.def_levels_buffer.as_deref()
    }

    fn get_rep_levels(&self) -> Option<&[i16]> {
        self.rep_levels_buffer.as_deref()
    }

    fn max_def_level(&self) -> i16 {
        self.record_reader.max_def_level()
    }
}

/// A [`ColumnValueDecoder`] for variable length byte arrays
struct ByteViewArrayColumnValueDecoder {
    dict: Option<ViewBuffer>,
    decoder: Option<ByteViewArrayDecoder>,
    validate_utf8: bool,
}

impl ColumnValueDecoder for ByteViewArrayColumnValueDecoder {
    type Buffer = ViewBuffer;

    fn new(desc: &ColumnDescPtr) -> Self {
        let validate_utf8 = desc.converted_type() == ConvertedType::UTF8;
        Self {
            dict: None,
            decoder: None,
            validate_utf8,
        }
    }

    fn set_validate_utf8(&mut self, validate_utf8: bool) {
        self.validate_utf8 = validate_utf8;
    }

    fn set_dict(
        &mut self,
        buf: Bytes,
        num_values: u32,
        encoding: Encoding,
        _is_sorted: bool,
    ) -> Result<()> {
        if !matches!(
            encoding,
            Encoding::PLAIN | Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
        ) {
            return Err(nyi_err!(
                "Invalid/Unsupported encoding type for dictionary: {}",
                encoding
            ));
        }

        let num_values = num_values as usize;
        let mut buffer = ViewBuffer::with_capacity(num_values);
        let mut decoder =
            ByteViewArrayDecoderPlain::new(buf, num_values, Some(num_values), self.validate_utf8);
        decoder.read(&mut buffer, usize::MAX)?;
        self.dict = Some(buffer);
        Ok(())
    }

    fn set_data(
        &mut self,
        encoding: Encoding,
        data: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
    ) -> Result<()> {
        self.decoder = Some(ByteViewArrayDecoder::new(
            encoding,
            data,
            num_levels,
            num_values,
            self.validate_utf8,
        )?);
        Ok(())
    }

    fn read(&mut self, out: &mut Self::Buffer, num_values: usize) -> Result<usize> {
        let decoder = self
            .decoder
            .as_mut()
            .ok_or_else(|| general_err!("no decoder set"))?;

        decoder.read(out, num_values, self.dict.as_ref())
    }

    fn skip_values(&mut self, num_values: usize) -> Result<usize> {
        let decoder = self
            .decoder
            .as_mut()
            .ok_or_else(|| general_err!("no decoder set"))?;

        decoder.skip(num_values, self.dict.as_ref())
    }
}

/// A generic decoder from uncompressed parquet value data to [`ViewBuffer`]
pub enum ByteViewArrayDecoder {
    Plain(ByteViewArrayDecoderPlain),
    Dictionary(ByteViewArrayDecoderDictionary),
    DeltaLength(ByteViewArrayDecoderDeltaLength),
    DeltaByteArray(ByteViewArrayDecoderDelta),
    Frse(Box<ByteViewArrayDecoderFrse>),
    FsstOnPair(Box<ByteViewArrayDecoderFsstOnPair>),
}

impl ByteViewArrayDecoder {
    pub fn new(
        encoding: Encoding,
        data: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
        validate_utf8: bool,
    ) -> Result<Self> {
        let decoder =
            match encoding {
                Encoding::PLAIN => ByteViewArrayDecoder::Plain(ByteViewArrayDecoderPlain::new(
                    data,
                    num_levels,
                    num_values,
                    validate_utf8,
                )),
                Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                    ByteViewArrayDecoder::Dictionary(ByteViewArrayDecoderDictionary::new(
                        data, num_levels, num_values,
                    )?)
                }
                Encoding::DELTA_LENGTH_BYTE_ARRAY => ByteViewArrayDecoder::DeltaLength(
                    ByteViewArrayDecoderDeltaLength::new(data, validate_utf8)?,
                ),
                Encoding::DELTA_BYTE_ARRAY => ByteViewArrayDecoder::DeltaByteArray(
                    ByteViewArrayDecoderDelta::new(data, validate_utf8)?,
                ),
                Encoding::FRSE => ByteViewArrayDecoder::Frse(Box::new(
                    ByteViewArrayDecoderFrse::new(data, num_levels, num_values, validate_utf8)?,
                )),
                Encoding::FSST => ByteViewArrayDecoder::FsstOnPair(Box::new(
                    ByteViewArrayDecoderFsstOnPair::new_fsst(
                        data,
                        num_levels,
                        num_values,
                        validate_utf8,
                    )?,
                )),
                Encoding::ONPAIR => ByteViewArrayDecoder::FsstOnPair(Box::new(
                    ByteViewArrayDecoderFsstOnPair::new_onpair(
                        data,
                        num_levels,
                        num_values,
                        validate_utf8,
                    )?,
                )),
                _ => {
                    return Err(general_err!(
                        "unsupported encoding for byte array: {}",
                        encoding
                    ));
                }
            };

        Ok(decoder)
    }

    /// Read up to `len` values to `out` with the optional dictionary
    pub fn read(
        &mut self,
        out: &mut ViewBuffer,
        len: usize,
        dict: Option<&ViewBuffer>,
    ) -> Result<usize> {
        match self {
            ByteViewArrayDecoder::Plain(d) => d.read(out, len),
            ByteViewArrayDecoder::Dictionary(d) => {
                let dict = dict
                    .ok_or_else(|| general_err!("dictionary required for dictionary encoding"))?;
                d.read(out, dict, len)
            }
            ByteViewArrayDecoder::DeltaLength(d) => d.read(out, len),
            ByteViewArrayDecoder::DeltaByteArray(d) => d.read(out, len),
            ByteViewArrayDecoder::Frse(d) => d.read(out, len),
            ByteViewArrayDecoder::FsstOnPair(d) => d.read(out, len),
        }
    }

    /// Skip `len` values
    pub fn skip(&mut self, len: usize, dict: Option<&ViewBuffer>) -> Result<usize> {
        match self {
            ByteViewArrayDecoder::Plain(d) => d.skip(len),
            ByteViewArrayDecoder::Dictionary(d) => {
                let dict = dict
                    .ok_or_else(|| general_err!("dictionary required for dictionary encoding"))?;
                d.skip(dict, len)
            }
            ByteViewArrayDecoder::DeltaLength(d) => d.skip(len),
            ByteViewArrayDecoder::DeltaByteArray(d) => d.skip(len),
            ByteViewArrayDecoder::Frse(d) => d.skip(len),
            ByteViewArrayDecoder::FsstOnPair(d) => d.skip(len),
        }
    }
}

/// Decoder from [`Encoding::PLAIN`] data to [`ViewBuffer`]
pub struct ByteViewArrayDecoderPlain {
    buf: Buffer,
    offset: usize,

    validate_utf8: bool,

    /// This is a maximum as the null count is not always known, e.g. value data from
    /// a v1 data page
    max_remaining_values: usize,
}

impl ByteViewArrayDecoderPlain {
    pub fn new(
        buf: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
        validate_utf8: bool,
    ) -> Self {
        Self {
            buf: Buffer::from(buf),
            offset: 0,
            max_remaining_values: num_values.unwrap_or(num_levels),
            validate_utf8,
        }
    }

    pub fn read(&mut self, output: &mut ViewBuffer, len: usize) -> Result<usize> {
        if self.validate_utf8 {
            self.read_impl::<true>(output, len)
        } else {
            self.read_impl::<false>(output, len)
        }
    }

    fn read_impl<const VALIDATE_UTF8: bool>(
        &mut self,
        output: &mut ViewBuffer,
        len: usize,
    ) -> Result<usize> {
        output.flush_staging();
        // avoid creating a new buffer if the last buffer is the same as the current buffer
        // This is especially useful when row-level filtering is applied, where we call lots of small `read` over the same buffer.
        let block_id = {
            if output.buffers.last().is_some_and(|x| x.ptr_eq(&self.buf)) {
                output.buffers.len() as u32 - 1
            } else {
                output.append_block(self.buf.clone())
            }
        };

        let to_read = len.min(self.max_remaining_values);

        let buf: &[u8] = self.buf.as_ref();
        let buf_len = buf.len();
        let mut end_offset = self.offset;
        let mut utf8_validation_begin = end_offset;

        output.views.reserve(to_read);

        // Safety: we reserved enough space in output.views
        // and we will only write up to to_read views / track how many views we wrote.
        // Ideally, we would use `Vec::extend` here, but this generates sub-optimal code.
        let views_ptr = output.views.as_mut_ptr().wrapping_add(output.views.len());
        for i in 0..to_read {
            let start_offset = end_offset + 4;

            if start_offset > buf_len {
                return Err(ParquetError::EOF("eof decoding byte array".into()));
            }

            // Safety: we have checked that start_offset <= buf_len
            let len = u32::from_le_bytes(
                unsafe { buf.get_unchecked(end_offset..start_offset) }
                    .try_into()
                    .unwrap(),
            );

            end_offset = start_offset
                .checked_add(len as usize)
                .filter(|&end| end <= buf_len)
                .ok_or_else(|| ParquetError::EOF("eof decoding byte array".into()))?;

            if VALIDATE_UTF8 {
                // It seems you are trying to understand what's going on here, take a breath and be patient.
                // Utf-8 validation is a non-trivial task, here are some background facts:
                // (1) Validating one 2048-byte string is much faster than validating 128 of 16-byte string.
                //     As shown in https://github.com/apache/arrow-rs/pull/6009#issuecomment-2211174229
                //     Potentially because the SIMD operations favor longer strings.
                // (2) Practical strings are short, 99% of strings are smaller than 100 bytes, as shown in paper:
                //     https://www.vldb.org/pvldb/vol17/p148-zeng.pdf, Figure 5f.
                // (3) Parquet plain encoding makes utf-8 validation harder,
                //     because it stores the length of each string right before the string.
                //     This means naive utf-8 validation will be slow, because the validation need to skip the length bytes.
                //     I.e., the validation cannot validate the buffer in one pass, but instead, validate strings chunk by chunk.
                //
                // Given the above observations, the goal is to do batch validation as much as possible.
                // The key idea is that if the length is smaller than 128 (99% of the case), then the length bytes are valid utf-8, as reasoned below:
                // If the length is smaller than 128, its 4-byte encoding are [0, 0, 0, len].
                // Each of the byte is a valid ASCII character, so they are valid utf-8.
                // Since they are all smaller than 128, the won't break a utf-8 code point (won't mess with later bytes).
                //
                // The implementation keeps a water mark `utf8_validation_begin` to track the beginning of the buffer that is not validated.
                // If the length is smaller than 128, then we continue to next string.
                // If the length is larger than 128, then we validate the buffer before the length bytes, and move the water mark to the beginning of next string.
                if len >= 128 {
                    // unfortunately, the len bytes may not be valid utf8, we need to wrap up and validate everything before it.
                    check_valid_utf8(unsafe {
                        buf.get_unchecked(utf8_validation_begin..start_offset - 4)
                    })?;
                    // move the cursor to skip the len bytes.
                    utf8_validation_begin = start_offset;
                }
            }

            let view = make_view(
                unsafe { buf.get_unchecked(start_offset..end_offset) },
                block_id,
                start_offset as u32,
            );
            // Safety: views_ptr is valid for writes, and we have reserved enough space.
            unsafe {
                views_ptr.add(i).write(view);
            }
        }

        // Safety: we have written `to_read` views to `views_ptr`
        unsafe {
            output.views.set_len(output.views.len() + to_read);
        }
        if VALIDATE_UTF8 {
            // validate values from the previously validated location up to (but not including)
            // the length of this string
            check_valid_utf8(unsafe { buf.get_unchecked(utf8_validation_begin..end_offset) })?;
        }

        self.offset = end_offset;
        self.max_remaining_values -= to_read;

        Ok(to_read)
    }

    pub fn skip(&mut self, to_skip: usize) -> Result<usize> {
        let to_skip = to_skip.min(self.max_remaining_values);
        let mut skip = 0;
        let buf: &[u8] = self.buf.as_ref();

        while self.offset < self.buf.len() && skip != to_skip {
            if self.offset + 4 > buf.len() {
                return Err(ParquetError::EOF("eof decoding byte array".into()));
            }
            let len_bytes: [u8; 4] = buf[self.offset..self.offset + 4].try_into().unwrap();
            let len = u32::from_le_bytes(len_bytes) as usize;
            self.offset = (self.offset + 4)
                .checked_add(len)
                .filter(|&end| end <= buf.len())
                .ok_or_else(|| ParquetError::EOF("eof decoding byte array".into()))?;
            skip += 1;
        }
        self.max_remaining_values -= skip;
        Ok(skip)
    }
}

pub struct ByteViewArrayDecoderDictionary {
    decoder: DictIndexDecoder,
}

impl ByteViewArrayDecoderDictionary {
    fn new(data: Bytes, num_levels: usize, num_values: Option<usize>) -> Result<Self> {
        Ok(Self {
            decoder: DictIndexDecoder::new(data, num_levels, num_values)?,
        })
    }

    /// Reads the next indexes from self.decoder
    /// the indexes are assumed to be indexes into `dict`
    /// the output values are written to output
    ///
    /// Assumptions / Optimization
    /// This function checks if dict.buffers() are the last buffers in `output`, and if so
    /// reuses the dictionary page buffers directly without copying data
    ///
    /// If the dictionary is empty, the buffer contains empty view.
    fn read(&mut self, output: &mut ViewBuffer, dict: &ViewBuffer, len: usize) -> Result<usize> {
        if dict.is_empty() || len == 0 {
            return Ok(0);
        }

        output.flush_staging();

        // Check if the last few buffer of `output`` are the same as the `dict` buffer
        // This is to avoid creating a new buffers if the same dictionary is used for multiple `read`
        let need_to_create_new_buffer = {
            if output.buffers.len() >= dict.buffers.len() {
                let offset = output.buffers.len() - dict.buffers.len();
                output.buffers[offset..]
                    .iter()
                    .zip(dict.buffers.iter())
                    .any(|(a, b)| !a.ptr_eq(b))
            } else {
                true
            }
        };

        if need_to_create_new_buffer {
            for b in &dict.buffers {
                output.buffers.push(b.clone());
            }
        }

        // Calculate the offset of the dictionary buffers in the output buffers
        // For example if the 2nd buffer in the dictionary is the 5th buffer in the output buffers,
        // then the base_buffer_idx is 5 - 2 = 3
        let base_buffer_idx = output.buffers.len() as u32 - dict.buffers.len() as u32;

        // Pre-reserve output capacity to avoid per-chunk reallocation in extend
        output.views.reserve(len);

        let mut error = None;
        let read = self.decoder.read(len, |keys| {
            if base_buffer_idx == 0 {
                // the dictionary buffers are the last buffers in output, we can directly use the views
                output
                    .views
                    .extend(keys.iter().map(|k| match dict.views.get(*k as usize) {
                        Some(&view) => view,
                        None => {
                            if error.is_none() {
                                error = Some(general_err!("invalid key={} for dictionary", *k));
                            }
                            0
                        }
                    }));
            } else {
                output
                    .views
                    .extend(keys.iter().map(|k| match dict.views.get(*k as usize) {
                        Some(&view) => {
                            let len = view as u32;
                            if len <= 12 {
                                view
                            } else {
                                let mut view = ByteView::from(view);
                                view.buffer_index += base_buffer_idx;
                                view.into()
                            }
                        }
                        None => {
                            if error.is_none() {
                                error = Some(general_err!("invalid key={} for dictionary", *k));
                            }
                            0
                        }
                    }));
            }
            Ok(())
        })?;
        if let Some(e) = error {
            return Err(e);
        }
        Ok(read)
    }

    fn skip(&mut self, dict: &ViewBuffer, to_skip: usize) -> Result<usize> {
        if dict.is_empty() {
            return Ok(0);
        }
        self.decoder.skip(to_skip)
    }
}

/// Decoder from [`Encoding::DELTA_LENGTH_BYTE_ARRAY`] data to [`ViewBuffer`]
pub struct ByteViewArrayDecoderDeltaLength {
    lengths: Vec<i32>,
    data: Bytes,
    length_offset: usize,
    data_offset: usize,
    validate_utf8: bool,
}

impl ByteViewArrayDecoderDeltaLength {
    fn new(data: Bytes, validate_utf8: bool) -> Result<Self> {
        let mut len_decoder = DeltaBitPackDecoder::<Int32Type>::new();
        len_decoder.set_data(data.clone(), 0)?;
        let values = len_decoder.values_left();

        let mut lengths = vec![0; values];
        len_decoder.get(&mut lengths)?;

        let mut total_bytes = 0;

        for l in &lengths {
            if *l < 0 {
                return Err(ParquetError::General(
                    "negative delta length byte array length".to_string(),
                ));
            }
            total_bytes += *l as usize;
        }

        if total_bytes + len_decoder.get_offset() > data.len() {
            return Err(ParquetError::General(
                "Insufficient delta length byte array bytes".to_string(),
            ));
        }

        Ok(Self {
            lengths,
            data,
            validate_utf8,
            length_offset: 0,
            data_offset: len_decoder.get_offset(),
        })
    }

    fn read(&mut self, output: &mut ViewBuffer, len: usize) -> Result<usize> {
        let to_read = len.min(self.lengths.len() - self.length_offset);
        output.views.reserve(to_read);

        let src_lengths = &self.lengths[self.length_offset..self.length_offset + to_read];

        // Zero copy convert `bytes::Bytes` into `arrow_buffer::Buffer`
        let bytes = Buffer::from(self.data.clone());
        let block_id = output.append_block(bytes);

        let mut current_offset = self.data_offset;
        let initial_offset = current_offset;

        output.views.extend(src_lengths.iter().map(|length| {
            let len = *length as u32;
            let start_offset = current_offset;
            current_offset += len as usize;
            // # Safety
            // The length and offset are guaranteed valid by the entry check in `new`
            make_view(
                &self.data[start_offset..start_offset + len as usize],
                block_id,
                start_offset as u32,
            )
        }));

        // Delta length encoding has continuous strings, so validate utf8 in one go
        // once each string is known to start on a character boundary
        if self.validate_utf8 {
            let mut start = initial_offset;
            for length in src_lengths {
                let end = start + *length as usize;
                check_utf8_value_start(&self.data[start..end])?;
                start = end;
            }
            check_valid_utf8(&self.data[initial_offset..current_offset])?;
        }

        self.data_offset = current_offset;
        self.length_offset += to_read;

        Ok(to_read)
    }

    fn skip(&mut self, to_skip: usize) -> Result<usize> {
        let remain_values = self.lengths.len() - self.length_offset;
        let to_skip = remain_values.min(to_skip);

        let src_lengths = &self.lengths[self.length_offset..self.length_offset + to_skip];
        let total_bytes: usize = src_lengths.iter().map(|x| *x as usize).sum();

        self.data_offset += total_bytes;
        self.length_offset += to_skip;
        Ok(to_skip)
    }
}

/// Decoder from [`Encoding::DELTA_BYTE_ARRAY`] to [`ViewBuffer`]
pub struct ByteViewArrayDecoderDelta {
    decoder: DeltaByteArrayDecoder,
    validate_utf8: bool,
}

impl ByteViewArrayDecoderDelta {
    fn new(data: Bytes, validate_utf8: bool) -> Result<Self> {
        Ok(Self {
            decoder: DeltaByteArrayDecoder::new(data)?,
            validate_utf8,
        })
    }

    // Unlike other encodings, we need to copy the data.
    //
    //  DeltaByteArray data is stored using shared prefixes/suffixes,
    // which results in potentially non-contiguous
    // strings, while Arrow encodings require contiguous strings
    //
    // <https://parquet.apache.org/docs/file-format/data-pages/encodings/#delta-strings-delta_byte_array--7>

    fn read(&mut self, output: &mut ViewBuffer, len: usize) -> Result<usize> {
        output.flush_staging();
        let to_reserve = len.min(self.decoder.remaining());
        output.views.reserve(to_reserve);

        // array buffer only have long strings
        let mut array_buffer: Vec<u8> = Vec::with_capacity(4096);

        let buffer_id = output.buffers.len() as u32;

        // Use unsafe ptr writes instead of per-element push to avoid
        // repeated length checks. Safety: we reserved enough space above.
        let views_ptr = output.views.as_mut_ptr();
        let initial_len = output.views.len();
        let mut write_count = 0;

        let read = if !self.validate_utf8 {
            self.decoder.read(len, |bytes| {
                let offset = array_buffer.len();
                let view = make_view(bytes, buffer_id, offset as u32);
                if bytes.len() > 12 {
                    // only copy the data to buffer if the string can not be inlined.
                    array_buffer.extend_from_slice(bytes);
                }

                // Safety: views_ptr is valid for writes, we reserved enough space,
                // and write_count < to_reserve.
                unsafe {
                    views_ptr.add(initial_len + write_count).write(view);
                }
                write_count += 1;
                Ok(())
            })?
        } else {
            // utf8 validation buffer has only short strings. These short
            // strings are inlined into the views but we copy them into a
            // contiguous buffer to accelerate validation.
            let mut utf8_validation_buffer = Vec::with_capacity(4096);

            let v = self.decoder.read(len, |bytes| {
                // Both buffers are validated whole, so each string must also start
                // on a character boundary
                check_utf8_value_start(bytes)?;
                let offset = array_buffer.len();
                let view = make_view(bytes, buffer_id, offset as u32);
                if bytes.len() > 12 {
                    // only copy the data to buffer if the string can not be inlined.
                    array_buffer.extend_from_slice(bytes);
                } else {
                    utf8_validation_buffer.extend_from_slice(bytes);
                }

                // Safety: views_ptr is valid for writes, we reserved enough space,
                // and write_count < to_reserve. Utf-8 validation is done later.
                unsafe {
                    views_ptr.add(initial_len + write_count).write(view);
                }
                write_count += 1;
                Ok(())
            })?;
            check_valid_utf8(&array_buffer)?;
            check_valid_utf8(&utf8_validation_buffer)?;
            v
        };

        // Safety: we wrote exactly `read` views via ptr writes above
        unsafe {
            output.views.set_len(initial_len + read);
        }

        let actual_block_id = output.append_block(Buffer::from_vec(array_buffer));
        assert_eq!(actual_block_id, buffer_id);
        Ok(read)
    }

    fn skip(&mut self, to_skip: usize) -> Result<usize> {
        self.decoder.skip(to_skip)
    }
}

/// High-bit mask covering the 12 inline value bytes (`bytes[4..16]`) of an Arrow ByteView `u128`.
const INLINE_NON_ASCII_MASK: u128 = 0x8080_8080_8080_8080_8080_8080_0000_0000;

fn validate_utf8_views(views: &[u128], data: &[u8], has_outlined: bool) -> Result<()> {
    if !has_outlined {
        for &view in views {
            if (view & INLINE_NON_ASCII_MASK) != 0 {
                let bytes = view.to_le_bytes();
                let len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
                std::str::from_utf8(&bytes[4..4 + len])
                    .map_err(|e| general_err!("encountered non UTF-8 data: {e}"))?;
            }
        }
        return Ok(());
    }
    std::str::from_utf8(data).map_err(|e| general_err!("encountered non UTF-8 data: {e}"))?;
    for &view in views {
        if (view.to_le_bytes()[4] & 0xC0) == 0x80 {
            return Err(general_err!(
                "encountered non UTF-8 data: value begins with a UTF-8 continuation byte"
            ));
        }
    }
    Ok(())
}

/// Decoder from [`Encoding::FRSE`] to [`ViewBuffer`]
pub struct ByteViewArrayDecoderFrse {
    page: frse::FrseBuf<Bytes>,
    validate_utf8: bool,
    mode: FrseByteViewMode,
    offset: usize,
    row_count: usize,
}

enum FrseByteViewMode {
    WholeDict {
        dict_cache: Option<FrseByteViewDictCache>,
    },
    Framed {
        data_scratch: Vec<u8>,
        offsets_scratch: Vec<u32>,
        views_scratch: Vec<u128>,
    },
}

enum FrseByteViewDictCache {
    /// Zero-copy `Flat` dictionary or bulk-materialized compact dictionary.
    Full {
        dict_views: Vec<u128>,
        dict_buffer: Option<Buffer>,
    },
    /// Lazy per-group cache for sparse reads on compact dictionaries (`FrontCoded16`,
    /// `FrontCodedSymbol16`, `SymbolFlat`). Untouched groups are never decoded or UTF-8 validated.
    Lazy {
        group_size: u32,
        decoded_groups: Vec<u64>,
        dict_data: Vec<u8>,
        dict_entries: Vec<LazyDictEntry>,
        group_data_scratch: Vec<u8>,
        group_offsets_scratch: Vec<u32>,
    },
}

#[derive(Clone, Copy)]
enum LazyDictEntry {
    Inline(u128),
    Long { start: u32, end: u32 },
}

impl FrseByteViewDictCache {
    #[cfg(test)]
    fn cache_identity_ptr(&self) -> usize {
        match self {
            Self::Full { dict_views, .. } => dict_views.as_ptr() as usize,
            Self::Lazy { dict_entries, .. } => dict_entries.as_ptr() as usize,
        }
    }
}

impl ByteViewArrayDecoderFrse {
    fn new(
        data: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
        validate_utf8: bool,
    ) -> Result<Self> {
        let page =
            crate::encodings::decoding::frse_decoder::open_frse_page(data, num_levels, num_values)?;
        let row_count = page.as_page().row_count() as usize;
        let mode = if page.as_page().whole_dictionary().is_some() {
            FrseByteViewMode::WholeDict { dict_cache: None }
        } else {
            FrseByteViewMode::Framed {
                data_scratch: Vec::new(),
                offsets_scratch: Vec::new(),
                views_scratch: Vec::new(),
            }
        };

        Ok(Self {
            page,
            validate_utf8,
            mode,
            offset: 0,
            row_count,
        })
    }

    #[cfg(test)]
    fn dict_cache(&self) -> Option<&FrseByteViewDictCache> {
        match &self.mode {
            FrseByteViewMode::WholeDict { dict_cache } => dict_cache.as_ref(),
            FrseByteViewMode::Framed { .. } => None,
        }
    }

    fn build_full_dict_cache(
        page: &frse::FrseBuf<Bytes>,
        wd: &frse::WholeDictView<'_>,
        validate_utf8: bool,
    ) -> Result<FrseByteViewDictCache> {
        let dict_count = wd.dictionary_count();
        let mut dict_views = Vec::with_capacity(dict_count as usize);
        let mut any_long = false;

        if let (Some(dict_data), Some(flat_range)) = (wd.dictionary_data(), wd.flat_bytes_range()) {
            if validate_utf8 {
                super::byte_array::validate_utf8_flat_whole_dict(wd, dict_data)?;
            }
            for id in 0..dict_count {
                let s = wd.dictionary_offset(id).unwrap();
                let e = wd.dictionary_offset(id + 1).unwrap();
                let bytes = &dict_data[s as usize..e as usize];
                if bytes.len() > 12 {
                    any_long = true;
                }
                dict_views.push(make_view(bytes, 0, s));
            }

            let dict_buffer = if any_long {
                if dict_data.len() > i32::MAX as usize {
                    return Err(general_err!(
                        "Invalid FRSE page: dictionary buffer exceeds i32::MAX"
                    ));
                }
                // Zero-copy slice of the Parquet page's backing `Bytes` into an Arrow `Buffer`.
                Some(Buffer::from(page.inner().slice(flat_range)))
            } else {
                None
            };

            Ok(FrseByteViewDictCache::Full {
                dict_views,
                dict_buffer,
            })
        } else {
            let mut dict_data = Vec::new();
            let mut dict_offsets = Vec::new();
            wd.materialize_dict(&mut dict_data, &mut dict_offsets);
            if validate_utf8 {
                super::byte_array::validate_utf8_offsets(&dict_data, &dict_offsets)?;
            }
            for pair in dict_offsets.windows(2) {
                let s = pair[0];
                let e = pair[1];
                let bytes = &dict_data[s as usize..e as usize];
                if bytes.len() > 12 {
                    any_long = true;
                }
                dict_views.push(make_view(bytes, 0, s));
            }
            let dict_buffer = if any_long {
                if dict_data.len() > i32::MAX as usize {
                    return Err(general_err!(
                        "Invalid FRSE page: dictionary buffer exceeds i32::MAX"
                    ));
                }
                Some(Buffer::from_vec(dict_data))
            } else {
                None
            };

            Ok(FrseByteViewDictCache::Full {
                dict_views,
                dict_buffer,
            })
        }
    }

    fn build_lazy_dict_cache(wd: &frse::WholeDictView<'_>) -> FrseByteViewDictCache {
        let dict_count = wd.dictionary_count() as usize;
        let group_size = wd.group_size().max(1);
        let n_groups = dict_count.div_ceil(group_size as usize);
        FrseByteViewDictCache::Lazy {
            group_size,
            decoded_groups: vec![0u64; n_groups.div_ceil(64)],
            dict_data: Vec::new(),
            dict_entries: vec![LazyDictEntry::Inline(0); dict_count],
            group_data_scratch: Vec::new(),
            group_offsets_scratch: Vec::new(),
        }
    }

    fn read(&mut self, output: &mut ViewBuffer, len: usize) -> Result<usize> {
        let remaining = self.row_count.saturating_sub(self.offset);
        let to_read = len.min(remaining);
        if to_read == 0 {
            return Ok(0);
        }

        let start = u32::try_from(self.offset)
            .map_err(|_| general_err!("Invalid FRSE page: row offset overflow"))?;
        let end = u32::try_from(self.offset + to_read)
            .map_err(|_| general_err!("Invalid FRSE page: row offset overflow"))?;

        let page = self.page.as_page();
        match &mut self.mode {
            FrseByteViewMode::WholeDict { dict_cache } => {
                let wd = page.whole_dictionary().expect("WholeDict mode");
                let validate_utf8 = self.validate_utf8;
                let is_flat = wd.dictionary_data().is_some();
                let dict_count = wd.dictionary_count() as usize;
                // Use Lazy per-group decoding only for genuinely sparse reads (e.g.
                // RowSelection late materialization with small `to_read` on a large compact
                // dictionary). Standard batch reads (to_read >= 256, e.g. 8192-row scans)
                // use Full so the 4-way SIMD dictionary buffer is shared zero-copy, and a
                // page that started in Lazy promotes to Full if a later read is large.
                let want_full = is_flat
                    || to_read == self.row_count
                    || to_read >= 256
                    || dict_count < 256;

                let cache = match dict_cache {
                    Some(FrseByteViewDictCache::Lazy { .. }) if want_full => {
                        let built = Self::build_full_dict_cache(&self.page, &wd, validate_utf8)?;
                        dict_cache.insert(built)
                    }
                    Some(cache) => cache,
                    None => {
                        let built = if want_full {
                            Self::build_full_dict_cache(&self.page, &wd, validate_utf8)?
                        } else {
                            Self::build_lazy_dict_cache(&wd)
                        };
                        dict_cache.insert(built)
                    }
                };

                match cache {
                    FrseByteViewDictCache::Full {
                        dict_views,
                        dict_buffer,
                    } => {
                        output.flush_staging();
                        let buffer_id = match dict_buffer {
                            Some(dict_buf) => {
                                if output.buffers.last().is_some_and(|b| b.ptr_eq(dict_buf)) {
                                    output.buffers.len() as u32 - 1
                                } else {
                                    output.append_block(dict_buf.clone())
                                }
                            }
                            None => 0,
                        };

                        wd.gather_views_range(start..end, dict_views, buffer_id, &mut output.views)
                            .map_err(|e| general_err!("FRSE decode error: {e}"))?;
                    }
                    FrseByteViewDictCache::Lazy {
                        group_size,
                        decoded_groups,
                        dict_data,
                        dict_entries,
                        group_data_scratch,
                        group_offsets_scratch,
                    } => {
                        let gs = *group_size;
                        output.views.reserve(to_read);
                        let res = wd
                            .try_for_each_id_chunk(start..end, |ids| {
                                for &dict_id in ids {
                                    if (dict_id as usize) >= dict_entries.len() {
                                        return std::ops::ControlFlow::Break(general_err!(
                                            "Invalid FRSE page: dictionary id {dict_id} out of bounds"
                                        ));
                                    }
                                    let g = dict_id / gs;
                                    let word = (g >> 6) as usize;
                                    let bit = 1u64 << (g & 63);
                                    if (decoded_groups[word] & bit) == 0 {
                                        if let Err(e) = wd.decode_group(
                                            g,
                                            group_data_scratch,
                                            group_offsets_scratch,
                                        ) {
                                            return std::ops::ControlFlow::Break(general_err!(
                                                "FRSE decode error: {e}"
                                            ));
                                        }
                                        if validate_utf8 {
                                            if let Err(e) = super::byte_array::validate_utf8_offsets(
                                                group_data_scratch,
                                                group_offsets_scratch,
                                            ) {
                                                return std::ops::ControlFlow::Break(e);
                                            }
                                        }
                                        let base_id = (g * gs) as usize;
                                        for (i, pair) in group_offsets_scratch.windows(2).enumerate()
                                        {
                                            let bytes = &group_data_scratch
                                                [pair[0] as usize..pair[1] as usize];
                                            if bytes.len() <= 12 {
                                                dict_entries[base_id + i] =
                                                    LazyDictEntry::Inline(make_view(bytes, 0, 0));
                                            } else {
                                                let s = match u32::try_from(dict_data.len()) {
                                                    Ok(v) => v,
                                                    Err(_) => {
                                                        return std::ops::ControlFlow::Break(
                                                            general_err!(
                                                                "Invalid FRSE page: lazy dictionary buffer exceeds u32::MAX"
                                                            ),
                                                        );
                                                    }
                                                };
                                                dict_data.extend_from_slice(bytes);
                                                let e = match u32::try_from(dict_data.len()) {
                                                    Ok(v) => v,
                                                    Err(_) => {
                                                        return std::ops::ControlFlow::Break(
                                                            general_err!(
                                                                "Invalid FRSE page: lazy dictionary buffer exceeds u32::MAX"
                                                            ),
                                                        );
                                                    }
                                                };
                                                dict_entries[base_id + i] =
                                                    LazyDictEntry::Long { start: s, end: e };
                                            }
                                        }
                                        decoded_groups[word] |= bit;
                                    }

                                    match dict_entries[dict_id as usize] {
                                        LazyDictEntry::Inline(view) => output.views.push(view),
                                        LazyDictEntry::Long { start: s, end: e } => {
                                            if let Err(err) = output
                                                .append_value(&dict_data[s as usize..e as usize])
                                            {
                                                return std::ops::ControlFlow::Break(err);
                                            }
                                        }
                                    }
                                }
                                std::ops::ControlFlow::Continue(())
                            })
                            .map_err(|e| general_err!("FRSE decode error: {e}"))?;
                        if let std::ops::ControlFlow::Break(err) = res {
                            return Err(err);
                        }
                    }
                }
            }
            FrseByteViewMode::Framed {
                data_scratch,
                offsets_scratch,
                views_scratch,
            } => {
                // Use single-pass L1-tiled `range_views` for standard batch reads (`to_read >= 256`),
                // eliminating the intermediate `offsets_scratch` allocation and cold-cache second pass.
                // Keep staging for tiny sparse reads (`to_read < 256`) to avoid buffer fragmentation.
                if to_read >= 256 {
                    output.flush_staging();
                    let buffer_id = output.buffers.len() as u32;
                    let has_outlined = if output.views.is_empty() {
                        page.decode()
                            .range_views(start..end, buffer_id, data_scratch, &mut output.views)
                            .map_err(|e| general_err!("FRSE decode error: {e}"))?
                    } else {
                        let outlined = page
                            .decode()
                            .range_views(start..end, buffer_id, data_scratch, views_scratch)
                            .map_err(|e| general_err!("FRSE decode error: {e}"))?;
                        output.views.extend_from_slice(views_scratch);
                        outlined
                    };

                    if self.validate_utf8 {
                        let slice_start = output.views.len() - to_read;
                        validate_utf8_views(
                            &output.views[slice_start..],
                            data_scratch,
                            has_outlined,
                        )?;
                    }

                    if has_outlined {
                        if i32::try_from(data_scratch.len()).is_err() {
                            return Err(general_err!(
                                "Invalid FRSE page: decoded view buffer exceeds i32::MAX"
                            ));
                        }
                        let data = std::mem::take(data_scratch);
                        let actual_block_id = output.append_block(Buffer::from_vec(data));
                        assert_eq!(actual_block_id, buffer_id);
                    }
                } else {
                    page.decode()
                        .range(start..end, data_scratch, offsets_scratch)
                        .map_err(|e| general_err!("FRSE decode error: {e}"))?;

                    if self.validate_utf8 {
                        super::byte_array::validate_utf8_offsets(data_scratch, offsets_scratch)?;
                    }

                    output.views.reserve(to_read);
                    for pair in offsets_scratch.windows(2) {
                        let s = pair[0] as usize;
                        let e = pair[1] as usize;
                        output.append_value(&data_scratch[s..e])?;
                    }
                }
            }
        }

        self.offset += to_read;
        Ok(to_read)
    }

    fn skip(&mut self, to_skip: usize) -> Result<usize> {
        let remaining = self.row_count.saturating_sub(self.offset);
        let skipped = to_skip.min(remaining);
        self.offset += skipped;
        Ok(skipped)
    }
}

enum FsstOrOnPairPage {
    Fsst(crate::encodings::decoding::fsst_onpair_decoder::FsstPage),
    OnPair(crate::encodings::decoding::fsst_onpair_decoder::OnPairPage),
}

/// Decoder from [`Encoding::FSST`] or [`Encoding::ONPAIR`] to [`ViewBuffer`].
pub struct ByteViewArrayDecoderFsstOnPair {
    page: FsstOrOnPairPage,
    validate_utf8: bool,
    offset: usize,
    row_count: usize,
    data_scratch: Vec<u8>,
    offsets_scratch: Vec<u32>,
}

impl ByteViewArrayDecoderFsstOnPair {
    fn new_fsst(
        data: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
        validate_utf8: bool,
    ) -> Result<Self> {
        let page = crate::encodings::decoding::fsst_onpair_decoder::FsstPage::open(
            data, num_levels, num_values,
        )?;
        let row_count = page.num_rows;
        Ok(Self {
            page: FsstOrOnPairPage::Fsst(page),
            validate_utf8,
            offset: 0,
            row_count,
            data_scratch: Vec::new(),
            offsets_scratch: Vec::new(),
        })
    }

    fn new_onpair(
        data: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
        validate_utf8: bool,
    ) -> Result<Self> {
        let page = crate::encodings::decoding::fsst_onpair_decoder::OnPairPage::open(
            data, num_levels, num_values,
        )?;
        let row_count = page.num_rows;
        Ok(Self {
            page: FsstOrOnPairPage::OnPair(page),
            validate_utf8,
            offset: 0,
            row_count,
            data_scratch: Vec::new(),
            offsets_scratch: Vec::new(),
        })
    }

    fn read(&mut self, output: &mut ViewBuffer, len: usize) -> Result<usize> {
        let remaining = self.row_count.saturating_sub(self.offset);
        let to_read = len.min(remaining);
        if to_read == 0 {
            return Ok(0);
        }
        let start = self.offset;
        let end = self.offset + to_read;
        match &mut self.page {
            FsstOrOnPairPage::Fsst(p) => {
                p.decode_range(start, end, &mut self.data_scratch, &mut self.offsets_scratch)?;
            }
            FsstOrOnPairPage::OnPair(p) => {
                p.decode_range(start, end, &mut self.data_scratch, &mut self.offsets_scratch)?;
            }
        }
        if self.validate_utf8 {
            super::byte_array::validate_utf8_offsets(&self.data_scratch, &self.offsets_scratch)?;
        }
        output.views.reserve(to_read);
        if to_read >= 256 && i32::try_from(self.data_scratch.len()).is_ok() {
            let mut any_long = false;
            output.flush_staging();
            let buffer_id = output.buffers.len() as u32;
            for pair in self.offsets_scratch.windows(2) {
                let s = pair[0] as usize;
                let e = pair[1] as usize;
                if e - s > 12 {
                    any_long = true;
                }
                output
                    .views
                    .push(make_view(&self.data_scratch[s..e], buffer_id, pair[0]));
            }
            if any_long {
                let data = std::mem::take(&mut self.data_scratch);
                let actual_block_id = output.append_block(Buffer::from_vec(data));
                assert_eq!(actual_block_id, buffer_id);
            }
        } else {
            for pair in self.offsets_scratch.windows(2) {
                let s = pair[0] as usize;
                let e = pair[1] as usize;
                output.append_value(&self.data_scratch[s..e])?;
            }
        }
        self.offset += to_read;
        Ok(to_read)
    }

    fn skip(&mut self, to_skip: usize) -> Result<usize> {
        let remaining = self.row_count.saturating_sub(self.offset);
        let skipped = to_skip.min(remaining);
        self.offset += skipped;
        Ok(skipped)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::StringViewArray;
    use arrow_buffer::Buffer;

    use crate::{
        arrow::{
            array_reader::test_util::{byte_array_all_encodings, encode_byte_array, utf8_column},
            buffer::view_buffer::ViewBuffer,
            record_reader::buffer::ValuesBuffer,
        },
        basic::Encoding,
        column::reader::decoder::ColumnValueDecoder,
        data_type::ByteArray,
    };

    use super::*;

    #[test]
    fn test_byte_array_string_view_decoder() {
        let (pages, encoded_dictionary) =
            byte_array_all_encodings(vec!["hello", "world", "large payload over 12 bytes", "b"]);

        let column_desc = utf8_column();
        let mut decoder = ByteViewArrayColumnValueDecoder::new(&column_desc);

        decoder
            .set_dict(encoded_dictionary, 4, Encoding::RLE_DICTIONARY, false)
            .unwrap();

        for (encoding, page) in pages {
            let mut output = ViewBuffer::with_capacity(0);
            decoder.set_data(encoding, page, 4, Some(4)).unwrap();

            assert_eq!(decoder.read(&mut output, 1).unwrap(), 1);
            assert_eq!(decoder.read(&mut output, 1).unwrap(), 1);
            assert_eq!(decoder.read(&mut output, 2).unwrap(), 2);
            assert_eq!(decoder.read(&mut output, 4).unwrap(), 0);

            assert_eq!(output.views.len(), 4);

            let valid = [false, false, true, true, false, true, true, false, false];
            let valid_buffer = Buffer::from_iter(valid.iter().copied());

            output
                .pad_nulls(0, 4, valid.len(), valid_buffer.as_slice())
                .unwrap();
            let array = output.into_array(Some(valid_buffer), &ArrowType::Utf8View);
            let strings = array.as_any().downcast_ref::<StringViewArray>().unwrap();

            assert_eq!(
                strings.iter().collect::<Vec<_>>(),
                vec![
                    None,
                    None,
                    Some("hello"),
                    Some("world"),
                    None,
                    Some("large payload over 12 bytes"),
                    Some("b"),
                    None,
                    None,
                ]
            );
        }
    }

    #[test]
    fn test_byte_view_array_plain_decoder_reuse_buffer() {
        let byte_array = vec!["hello", "world", "large payload over 12 bytes", "b"];
        let byte_array: Vec<ByteArray> = byte_array.into_iter().map(|x| x.into()).collect();
        let pages = encode_byte_array(Encoding::PLAIN, &byte_array);

        let column_desc = utf8_column();
        let mut decoder = ByteViewArrayColumnValueDecoder::new(&column_desc);

        let mut view_buffer = ViewBuffer::with_capacity(0);
        decoder.set_data(Encoding::PLAIN, pages, 4, None).unwrap();
        decoder.read(&mut view_buffer, 1).unwrap();
        decoder.read(&mut view_buffer, 1).unwrap();
        assert_eq!(view_buffer.buffers.len(), 1);

        decoder.read(&mut view_buffer, 1).unwrap();
        assert_eq!(view_buffer.buffers.len(), 1);
    }

    #[test]
    fn test_byte_view_array_plain_decoder_read_length_overflow_returns_error() {
        // A length of 0xFFFF_FFFC after a 4 byte prefix ends at offset 2^32,
        // which is 0 in a 32-bit usize.
        let buffer = Bytes::from_static(&[0xFC, 0xFF, 0xFF, 0xFF, b'a', b'b', b'c', b'd']);
        for validate_utf8 in [false, true] {
            let mut decoder =
                ByteViewArrayDecoderPlain::new(buffer.clone(), 1, Some(1), validate_utf8);
            let mut output = ViewBuffer::with_capacity(0);

            let error = decoder.read(&mut output, 1).unwrap_err();
            assert!(matches!(error, ParquetError::EOF(_)), "{error}");
            assert!(output.views.is_empty());
        }
    }

    #[test]
    fn test_byte_view_array_plain_decoder_skip_past_end_returns_error() {
        let buffer = Bytes::from_static(&[0xFF, 0xFF, 0, 0, b'a']);
        let mut decoder = ByteViewArrayDecoderPlain::new(buffer, 2, Some(2), false);

        let error = decoder.skip(1).unwrap_err();
        assert!(matches!(error, ParquetError::EOF(_)), "{error}");
        assert_eq!(decoder.offset, 0);
        assert_eq!(decoder.max_remaining_values, 2);
    }

    fn encode_frse_page(rows: &[&[u8]]) -> (Bytes, frse::FrseBuf<Vec<u8>>) {
        let buf = frse::FrseCodec::default().encode(rows).unwrap();
        let bytes = Bytes::copy_from_slice(buf.as_bytes());
        (bytes, buf)
    }

    #[test]
    fn test_byte_view_array_frse_whole_dictionary_utf8_and_binary() {
        let dict_entries: [&[u8]; 6] = [
            b"",
            b"short",
            b"twelve_bytes",
            b"thirteen_byte",
            b"a much longer repeated string value for dictionary view testing",
            "unicode_🚀_value_exceeding_twelve_bytes".as_bytes(),
        ];
        let rows: Vec<&[u8]> = (0..250)
            .map(|i| dict_entries[i % dict_entries.len()])
            .collect();
        let (page, buf) = encode_frse_page(&rows);
        assert!(
            buf.as_page().whole_dictionary().is_some(),
            "expected WholeDictionary FRSE block"
        );

        // Decode into StringViewArray across multiple small batches and skips, including
        // reading into a ViewBuffer that already contains a buffer (buffer_id > 0).
        let mut decoder =
            ByteViewArrayDecoderFrse::new(page.clone(), rows.len(), Some(rows.len()), true)
                .unwrap();
        let mut output = ViewBuffer::with_capacity(0);
        output.append_block(Buffer::from_slice_ref(b"preexisting_buffer_data"));

        let mut expected_rows: Vec<&str> = Vec::new();
        assert_eq!(decoder.read(&mut output, 13).unwrap(), 13);
        expected_rows.extend(rows[0..13].iter().map(|b| std::str::from_utf8(b).unwrap()));
        assert_eq!(output.buffers.len(), 2);

        assert_eq!(decoder.skip(19).unwrap(), 19);
        assert_eq!(decoder.read(&mut output, 71).unwrap(), 71);
        expected_rows.extend(
            rows[32..103]
                .iter()
                .map(|b| std::str::from_utf8(b).unwrap()),
        );
        // Repeated read into the same ViewBuffer reuses the attached dictionary buffer.
        assert_eq!(output.buffers.len(), 2);

        assert_eq!(decoder.skip(64).unwrap(), 64);
        assert_eq!(decoder.read(&mut output, 200).unwrap(), 83);
        expected_rows.extend(
            rows[167..250]
                .iter()
                .map(|b| std::str::from_utf8(b).unwrap()),
        );
        assert_eq!(decoder.read(&mut output, 10).unwrap(), 0);
        assert_eq!(decoder.skip(10).unwrap(), 0);

        let array = output.into_array(None, &ArrowType::Utf8View);
        let strings = array.as_any().downcast_ref::<StringViewArray>().unwrap();
        let actual: Vec<&str> = strings.iter().map(|v| v.unwrap()).collect();
        assert_eq!(actual, expected_rows);

        // Decode into BinaryViewArray across separate per-batch ViewBuffers (buffer_id == 0).
        let mut bin_decoder =
            ByteViewArrayDecoderFrse::new(page, rows.len(), Some(rows.len()), false).unwrap();
        let mut pos = 0usize;
        for step in [7usize, 64, 5, 100, 100] {
            let mut batch = ViewBuffer::with_capacity(0);
            let n = bin_decoder.read(&mut batch, step).unwrap();
            let array = batch.into_array(None, &ArrowType::BinaryView);
            let bins = array
                .as_any()
                .downcast_ref::<arrow_array::BinaryViewArray>()
                .unwrap();
            let actual: Vec<&[u8]> = bins.iter().map(|v| v.unwrap()).collect();
            assert_eq!(actual, &rows[pos..pos + n]);
            pos += n;
            let skipped = bin_decoder.skip(3).unwrap();
            pos += skipped;
        }
        assert_eq!(pos, rows.len());
    }

    #[test]
    fn test_byte_view_array_frse_whole_dictionary_short_only_no_buffer() {
        let dict_entries: [&[u8]; 4] = [b"", b"a", b"hello", b"123456789012"];
        let rows: Vec<&[u8]> = (0..160)
            .map(|i| dict_entries[i % dict_entries.len()])
            .collect();
        let (page, buf) = encode_frse_page(&rows);
        assert!(buf.as_page().whole_dictionary().is_some());

        let mut decoder =
            ByteViewArrayDecoderFrse::new(page, rows.len(), Some(rows.len()), true).unwrap();
        let mut output = ViewBuffer::with_capacity(0);
        assert_eq!(decoder.read(&mut output, 50).unwrap(), 50);
        assert_eq!(decoder.skip(30).unwrap(), 30);
        assert_eq!(decoder.read(&mut output, 100).unwrap(), 80);
        assert!(output.buffers.is_empty());

        let array = output.into_array(None, &ArrowType::Utf8View);
        let strings = array.as_any().downcast_ref::<StringViewArray>().unwrap();
        let actual: Vec<&[u8]> = strings.iter().map(|v| v.unwrap().as_bytes()).collect();
        let mut expected = Vec::new();
        expected.extend_from_slice(&rows[..50]);
        expected.extend_from_slice(&rows[80..]);
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_byte_view_array_frse_whole_dictionary_invalid_utf8() {
        let dict_entries: [&[u8]; 3] = [
            b"valid_short",
            b"valid_long_string_over_twelve_bytes",
            b"invalid_utf8_\xff\xfe_long_value",
        ];
        let rows: Vec<&[u8]> = (0..150)
            .map(|i| dict_entries[i % dict_entries.len()])
            .collect();
        let (page, buf) = encode_frse_page(&rows);
        assert!(buf.as_page().whole_dictionary().is_some());

        // Page open and skip are lazy; invalid UTF-8 is rejected on first read().
        let mut decoder =
            ByteViewArrayDecoderFrse::new(page.clone(), rows.len(), Some(rows.len()), true)
                .unwrap();
        assert_eq!(decoder.skip(10).unwrap(), 10);
        let mut output = ViewBuffer::with_capacity(0);
        let err = decoder.read(&mut output, rows.len());
        assert!(
            err.is_err(),
            "expected invalid UTF-8 error on first read for WholeDictionary"
        );

        // Same page succeeds when UTF-8 validation is disabled (BinaryView).
        let mut decoder =
            ByteViewArrayDecoderFrse::new(page, rows.len(), Some(rows.len()), false).unwrap();
        let mut output = ViewBuffer::with_capacity(0);
        assert_eq!(decoder.read(&mut output, rows.len()).unwrap(), rows.len());
        let array = output.into_array(None, &ArrowType::BinaryView);
        let bins = array
            .as_any()
            .downcast_ref::<arrow_array::BinaryViewArray>()
            .unwrap();
        let actual: Vec<&[u8]> = bins.iter().map(|v| v.unwrap()).collect();
        assert_eq!(actual, rows);
    }

    #[test]
    fn test_byte_view_array_frse_whole_dictionary_lazy_skip_and_nulls() {
        let dict_entries: [&[u8]; 4] = [
            b"short",
            b"twelve_bytes",
            b"long_dictionary_entry_for_lazy_skip_and_null_testing",
            b"another_long_entry_exceeding_inline_threshold",
        ];
        let rows: Vec<&[u8]> = (0..180)
            .map(|i| dict_entries[i % dict_entries.len()])
            .collect();
        let (page, buf) = encode_frse_page(&rows);
        assert!(buf.as_page().whole_dictionary().is_some());

        // Skipping the entire page never materializes dict_cache.
        let mut skip_decoder =
            ByteViewArrayDecoderFrse::new(page.clone(), rows.len(), Some(rows.len()), true)
                .unwrap();
        assert!(skip_decoder.dict_cache().is_none());
        assert_eq!(skip_decoder.skip(100).unwrap(), 100);
        assert_eq!(skip_decoder.skip(100).unwrap(), 80);
        assert_eq!(skip_decoder.skip(10).unwrap(), 0);
        assert_eq!(skip_decoder.offset, rows.len());
        assert!(skip_decoder.dict_cache().is_none());

        // Interleaved skip() + read() with nulls for both Utf8View and BinaryView,
        // verifying lazy initialization on first read() and reuse across subsequent reads.
        for (validate_utf8, arrow_type) in
            [(true, ArrowType::Utf8View), (false, ArrowType::BinaryView)]
        {
            let mut decoder = ByteViewArrayDecoderFrse::new(
                page.clone(),
                rows.len(),
                Some(rows.len()),
                validate_utf8,
            )
            .unwrap();
            assert!(decoder.dict_cache().is_none());

            // Skip before first read keeps dict_cache uninitialized.
            assert_eq!(decoder.skip(15).unwrap(), 15);
            assert!(decoder.dict_cache().is_none());

            let mut output = ViewBuffer::with_capacity(0);
            assert_eq!(decoder.read(&mut output, 4).unwrap(), 4);
            let dict_views_ptr = decoder
                .dict_cache()
                .expect("dict_cache should be initialized after first read")
                .cache_identity_ptr();

            assert_eq!(decoder.skip(65).unwrap(), 65);
            assert_eq!(decoder.read(&mut output, 3).unwrap(), 3);
            let dict_views_ptr_after = decoder
                .dict_cache()
                .expect("dict_cache should remain initialized")
                .cache_identity_ptr();
            assert_eq!(dict_views_ptr, dict_views_ptr_after);

            // Pad with nulls into a 10-element array (7 non-nulls, 3 nulls).
            let valid = [
                true, false, true, true, false, true, true, true, false, true,
            ];
            let valid_buffer = Buffer::from_iter(valid.iter().copied());
            output
                .pad_nulls(0, 7, valid.len(), valid_buffer.as_slice())
                .unwrap();
            let array = output.into_array(Some(valid_buffer), &arrow_type);

            let expected_values: Vec<&[u8]> = rows[15..19]
                .iter()
                .chain(rows[84..87].iter())
                .copied()
                .collect();
            let mut val_iter = expected_values.into_iter();
            let expected: Vec<Option<&[u8]>> = valid
                .iter()
                .map(|&v| if v { val_iter.next() } else { None })
                .collect();

            match arrow_type {
                ArrowType::Utf8View => {
                    let strings = array.as_any().downcast_ref::<StringViewArray>().unwrap();
                    let actual: Vec<Option<&[u8]>> =
                        strings.iter().map(|v| v.map(str::as_bytes)).collect();
                    assert_eq!(actual, expected);
                }
                ArrowType::BinaryView => {
                    let bins = array
                        .as_any()
                        .downcast_ref::<arrow_array::BinaryViewArray>()
                        .unwrap();
                    let actual: Vec<Option<&[u8]>> = bins.iter().collect();
                    assert_eq!(actual, expected);
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn test_byte_view_array_frse_framed_short_only_and_mixed() {
        // Short-only (<= 12B) unique rows -> Framed mode, no Buffer attached.
        let short_owned: Vec<String> = (0..200).map(|i| format!("k{i:04}")).collect();
        let short_rows: Vec<&[u8]> = short_owned.iter().map(|s| s.as_bytes()).collect();
        let (short_page, short_buf) = encode_frse_page(&short_rows);
        assert!(
            short_buf.as_page().whole_dictionary().is_none(),
            "expected non-WholeDictionary FRSE block for unique short strings"
        );

        let mut decoder = ByteViewArrayDecoderFrse::new(
            short_page,
            short_rows.len(),
            Some(short_rows.len()),
            true,
        )
        .unwrap();
        let mut output = ViewBuffer::with_capacity(0);
        assert_eq!(decoder.read(&mut output, 40).unwrap(), 40);
        assert_eq!(decoder.skip(25).unwrap(), 25);
        assert_eq!(decoder.read(&mut output, 60).unwrap(), 60);
        assert_eq!(decoder.skip(15).unwrap(), 15);
        assert_eq!(decoder.read(&mut output, 100).unwrap(), 60);
        assert!(output.buffers.is_empty());

        let array = output.into_array(None, &ArrowType::Utf8View);
        let strings = array.as_any().downcast_ref::<StringViewArray>().unwrap();
        let actual: Vec<&str> = strings.iter().map(|v| v.unwrap()).collect();
        let mut expected: Vec<&str> = Vec::new();
        expected.extend(short_owned[0..40].iter().map(String::as_str));
        expected.extend(short_owned[65..125].iter().map(String::as_str));
        expected.extend(short_owned[140..200].iter().map(String::as_str));
        assert_eq!(actual, expected);

        // Mixed-length unique rows: first 40 short (<= 12B), next 160 alternating short/long.
        let mixed_owned: Vec<String> = (0..200)
            .map(|i| {
                if i < 40 || i % 2 == 0 {
                    format!("s{i:04}")
                } else {
                    format!("long_unique_framed_payload_row_{i:04}_end")
                }
            })
            .collect();
        let mixed_rows: Vec<&[u8]> = mixed_owned.iter().map(|s| s.as_bytes()).collect();
        let (mixed_page, mixed_buf) = encode_frse_page(&mixed_rows);
        assert!(
            mixed_buf.as_page().whole_dictionary().is_none(),
            "expected non-WholeDictionary FRSE block for unique mixed strings"
        );

        let mut decoder = ByteViewArrayDecoderFrse::new(
            mixed_page,
            mixed_rows.len(),
            Some(mixed_rows.len()),
            true,
        )
        .unwrap();

        // Batch 1: short-only slice -> no buffer appended, scratch reused.
        let mut batch1 = ViewBuffer::with_capacity(0);
        assert_eq!(decoder.read(&mut batch1, 30).unwrap(), 30);
        assert!(batch1.buffers.is_empty());
        let arr1 = batch1.into_array(None, &ArrowType::Utf8View);
        let s1: Vec<&str> = arr1
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap())
            .collect();
        assert_eq!(
            s1,
            mixed_owned[0..30]
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );

        // Skip across short/long boundary and read mixed batches.
        assert_eq!(decoder.skip(15).unwrap(), 15);
        let mut batch2 = ViewBuffer::with_capacity(0);
        assert_eq!(decoder.read(&mut batch2, 55).unwrap(), 55);
        assert_eq!(decoder.skip(20).unwrap(), 20);
        assert_eq!(decoder.read(&mut batch2, 200).unwrap(), 80);

        let arr2 = batch2.into_array(None, &ArrowType::Utf8View);
        let sv2 = arr2.as_any().downcast_ref::<StringViewArray>().unwrap();
        assert_eq!(sv2.data_buffers().len(), 1);
        let s2: Vec<&str> = sv2.iter().map(|v| v.unwrap()).collect();
        let mut expected2: Vec<&str> = Vec::new();
        expected2.extend(mixed_owned[45..100].iter().map(String::as_str));
        expected2.extend(mixed_owned[120..200].iter().map(String::as_str));
        assert_eq!(s2, expected2);
    }

    #[test]
    fn test_byte_view_array_frse_framed_sparse_reads_coalesce_buffers() {
        let rows_owned: Vec<String> = (0..1000)
            .map(|i| format!("https://cdn.example.org/assets/v2/item-{i:06}-payload.json"))
            .collect();
        let rows: Vec<&[u8]> = rows_owned.iter().map(String::as_bytes).collect();
        let (page, buf) = encode_frse_page(&rows);
        assert!(
            buf.as_page().whole_dictionary().is_none(),
            "expected Framed FRSE block for unique URLs"
        );

        let mut decoder =
            ByteViewArrayDecoderFrse::new(page, rows.len(), Some(rows.len()), true).unwrap();
        let mut output = ViewBuffer::with_capacity(500);
        let mut expected: Vec<&str> = Vec::with_capacity(500);

        // 500 scattered 1-row reads (select 1, skip 1) of >12B strings.
        for i in (0..1000).step_by(2) {
            assert_eq!(decoder.read(&mut output, 1).unwrap(), 1);
            expected.push(rows_owned[i].as_str());
            assert_eq!(decoder.skip(1).unwrap(), 1);
        }

        let array = output.into_array(None, &ArrowType::Utf8View);
        let strings = array.as_any().downcast_ref::<StringViewArray>().unwrap();
        assert!(
            strings.data_buffers().len() <= 2,
            "expected coalesced data_buffers (<= 2), got {}",
            strings.data_buffers().len()
        );
        let actual: Vec<&str> = strings.iter().map(|v| v.unwrap()).collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_byte_view_array_frse_compact_whole_dict_lazy_per_group_multi_batch() {
        // Build a large sorted dictionary (> 256 distinct long URLs with shared prefixes)
        // repeated across rows so FRSE selects compact WholeDictionary (FrontCoded16 /
        // FrontCodedSymbol16 / SymbolFlat).
        let distinct: Vec<String> = (0..512)
            .map(|i| {
                if i % 5 == 0 {
                    format!("s{i:03}")
                } else {
                    format!("https://cdn.example.org/region-{:02}/asset-{i:04}-payload.json", i / 32)
                }
            })
            .collect();
        let rows_owned: Vec<String> = (0..4096)
            .map(|r| distinct[(r / 8) % distinct.len()].clone())
            .collect();
        let rows: Vec<&[u8]> = rows_owned.iter().map(String::as_bytes).collect();
        let (page, buf) = encode_frse_page(&rows);
        let wd = buf
            .as_page()
            .whole_dictionary()
            .expect("expected WholeDictionary FRSE block");
        assert!(
            wd.dictionary_data().is_none(),
            "expected compact (non-Flat) WholeDictionary for large sorted URL dictionary"
        );

        for (validate_utf8, arrow_type) in
            [(true, ArrowType::Utf8View), (false, ArrowType::BinaryView)]
        {
            let mut decoder = ByteViewArrayDecoderFrse::new(
                page.clone(),
                rows.len(),
                Some(rows.len()),
                validate_utf8,
            )
            .unwrap();

            // Sparse reads across two separate batches (consume_batch / ViewBuffer reset).
            let mut batch1 = ViewBuffer::with_capacity(0);
            assert_eq!(decoder.read(&mut batch1, 3).unwrap(), 3);
            assert!(
                matches!(decoder.dict_cache(), Some(FrseByteViewDictCache::Lazy { .. })),
                "sparse first read should use Lazy per-group cache"
            );
            assert_eq!(decoder.skip(100).unwrap(), 100);
            assert_eq!(decoder.read(&mut batch1, 2).unwrap(), 2);

            let arr1 = batch1.into_array(None, &arrow_type);
            let expected1: Vec<&[u8]> = rows[0..3].iter().chain(rows[103..105].iter()).copied().collect();
            match arrow_type {
                ArrowType::Utf8View => {
                    let s = arr1.as_any().downcast_ref::<StringViewArray>().unwrap();
                    assert_eq!(s.iter().map(|v| v.unwrap().as_bytes()).collect::<Vec<_>>(), expected1);
                }
                ArrowType::BinaryView => {
                    let b = arr1.as_any().downcast_ref::<arrow_array::BinaryViewArray>().unwrap();
                    assert_eq!(b.iter().map(|v| v.unwrap()).collect::<Vec<_>>(), expected1);
                }
                _ => unreachable!(),
            }

            // Second batch reuses the same Lazy cache without mutating batch1's Buffers.
            let mut batch2 = ViewBuffer::with_capacity(0);
            assert_eq!(decoder.skip(500).unwrap(), 500);
            assert_eq!(decoder.read(&mut batch2, 4).unwrap(), 4);
            let arr2 = batch2.into_array(None, &arrow_type);
            let expected2: Vec<&[u8]> = rows[605..609].to_vec();
            match arrow_type {
                ArrowType::Utf8View => {
                    let s = arr2.as_any().downcast_ref::<StringViewArray>().unwrap();
                    assert_eq!(s.iter().map(|v| v.unwrap().as_bytes()).collect::<Vec<_>>(), expected2);
                }
                ArrowType::BinaryView => {
                    let b = arr2.as_any().downcast_ref::<arrow_array::BinaryViewArray>().unwrap();
                    assert_eq!(b.iter().map(|v| v.unwrap()).collect::<Vec<_>>(), expected2);
                }
                _ => unreachable!(),
            }

            // Verify most dictionary groups were never decoded.
            if let Some(FrseByteViewDictCache::Lazy { decoded_groups, .. }) = decoder.dict_cache() {
                let decoded_count: u32 = decoded_groups.iter().map(|w| w.count_ones()).sum();
                let total_groups = wd.dictionary_count().div_ceil(wd.group_size().max(1));
                assert!(
                    decoded_count < total_groups,
                    "expected untouched groups to remain undecoded ({decoded_count} < {total_groups})"
                );
            }

            // A subsequent dense read (>= 256 rows) promotes the cache from Lazy to Full.
            let mut batch3 = ViewBuffer::with_capacity(0);
            assert_eq!(decoder.read(&mut batch3, 512).unwrap(), 512);
            assert!(
                matches!(decoder.dict_cache(), Some(FrseByteViewDictCache::Full { .. })),
                "dense subsequent read should promote Lazy cache to Full"
            );
            let arr3 = batch3.into_array(None, &arrow_type);
            let expected3: Vec<&[u8]> = rows[609..1121].to_vec();
            match arrow_type {
                ArrowType::Utf8View => {
                    let s = arr3.as_any().downcast_ref::<StringViewArray>().unwrap();
                    assert_eq!(s.iter().map(|v| v.unwrap().as_bytes()).collect::<Vec<_>>(), expected3);
                }
                ArrowType::BinaryView => {
                    let b = arr3.as_any().downcast_ref::<arrow_array::BinaryViewArray>().unwrap();
                    assert_eq!(b.iter().map(|v| v.unwrap()).collect::<Vec<_>>(), expected3);
                }
                _ => unreachable!(),
            }
        }
    }
}
