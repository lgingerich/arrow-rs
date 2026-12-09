// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Benchmarks comparing decoded [`ArrowPredicateFn`] evaluation against
//! [`PushdownExpr`] evaluation directly on dictionary-encoded Parquet pages.

use std::sync::Arc;

use arrow::compute::kernels::cmp::eq;
use arrow_array::{ArrayRef, Int64Array, RecordBatch, Scalar, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use parquet::arrow::arrow_reader::{
    ArrowPredicateFn, ArrowReaderMetadata, ParquetRecordBatchReaderBuilder, PushdownExpr, RowFilter,
};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rand::{RngExt, SeedableRng, rngs::StdRng};

const NUM_ROWS: usize = 100_000;
const CARDINALITY: usize = 100;

struct BenchData {
    bytes: Bytes,
    metadata: ArrowReaderMetadata,
}

fn build_bench_data() -> BenchData {
    let mut rng = StdRng::seed_from_u64(42);
    let dict_strings: Vec<String> = (0..CARDINALITY)
        .map(|i| format!("category_value_{i:04}_payload"))
        .collect();

    // 0: payload column projected in output so filtering avoids decoding it
    let payload: Vec<i64> = (0..NUM_ROWS as i64).collect();

    // 1: random non-null dictionary-encoded strings (~1% per value, bit-packed)
    let str_random: Vec<&str> = (0..NUM_ROWS)
        .map(|_| dict_strings[rng.random_range(0..CARDINALITY)].as_str())
        .collect();

    // 2: clustered non-null dictionary-encoded strings (~1% per value, RLE runs)
    let run_len = NUM_ROWS / CARDINALITY;
    let str_clustered: Vec<&str> = (0..NUM_ROWS)
        .map(|i| dict_strings[(i / run_len).min(CARDINALITY - 1)].as_str())
        .collect();

    // 3: random nullable dictionary-encoded strings (~10% nulls)
    let str_nullable: Vec<Option<&str>> = (0..NUM_ROWS)
        .map(|_| {
            if rng.random_ratio(1, 10) {
                None
            } else {
                Some(dict_strings[rng.random_range(0..CARDINALITY)].as_str())
            }
        })
        .collect();

    // 4: random non-null dictionary-encoded int64 (~1% per value)
    let int_random: Vec<i64> = (0..NUM_ROWS)
        .map(|_| rng.random_range(0..CARDINALITY as i64))
        .collect();

    // 5: binary-ish random non-null dictionary-encoded int64 (~50% selectivity)
    let int_half: Vec<i64> = (0..NUM_ROWS).map(|_| rng.random_range(0..2)).collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("payload", DataType::Int64, false),
        Field::new("str_random", DataType::Utf8, false),
        Field::new("str_clustered", DataType::Utf8, false),
        Field::new("str_nullable", DataType::Utf8, true),
        Field::new("int_random", DataType::Int64, false),
        Field::new("int_half", DataType::Int64, false),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(payload)) as ArrayRef,
            Arc::new(StringArray::from(str_random)) as ArrayRef,
            Arc::new(StringArray::from(str_clustered)) as ArrayRef,
            Arc::new(StringArray::from(str_nullable)) as ArrayRef,
            Arc::new(Int64Array::from(int_random)) as ArrayRef,
            Arc::new(Int64Array::from(int_half)) as ArrayRef,
        ],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_dictionary_enabled(true)
        .build();

    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let bytes = Bytes::from(buf);
    let metadata = ArrowReaderMetadata::load(&bytes, Default::default()).unwrap();
    BenchData { bytes, metadata }
}

fn run_query(data: &BenchData, projection: ProjectionMask, filter: RowFilter) -> usize {
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
        data.bytes.clone(),
        data.metadata.clone(),
    )
    .with_projection(projection)
    .with_row_filter(filter)
    .build()
    .unwrap();
    let mut rows = 0;
    for batch in reader {
        rows += batch.unwrap().num_rows();
    }
    rows
}

fn make_str_eq_filter(
    mask: ProjectionMask,
    needle: &'static str,
    pushdown: bool,
) -> Box<dyn parquet::arrow::arrow_reader::ArrowPredicate> {
    let pred = ArrowPredicateFn::new(mask, move |batch| {
        let scalar = StringArray::new_scalar(needle);
        eq(batch.column(0), &scalar)
    });
    if pushdown {
        let scalar = Scalar::new(Arc::new(StringArray::from(vec![needle])) as ArrayRef);
        Box::new(pred.with_pushdown_expr(PushdownExpr::eq(scalar)))
    } else {
        Box::new(pred)
    }
}

fn make_i64_eq_filter(
    mask: ProjectionMask,
    needle: i64,
    pushdown: bool,
) -> Box<dyn parquet::arrow::arrow_reader::ArrowPredicate> {
    let pred = ArrowPredicateFn::new(mask, move |batch| {
        let scalar = Int64Array::new_scalar(needle);
        eq(batch.column(0), &scalar)
    });
    if pushdown {
        let scalar = Scalar::new(Arc::new(Int64Array::from(vec![needle])) as ArrayRef);
        Box::new(pred.with_pushdown_expr(PushdownExpr::eq(scalar)))
    } else {
        Box::new(pred)
    }
}

fn bench_encoded_pushdown(c: &mut Criterion) {
    let data = build_bench_data();
    let parquet_schema = data.metadata.parquet_schema();
    let out_proj = ProjectionMask::leaves(parquet_schema, [0]);

    let str_cases: &[(&str, usize, &'static str)] = &[
        ("random_miss_0pct", 1, "not_in_dictionary"),
        ("random_hit_1pct", 1, "category_value_0042_payload"),
        ("clustered_hit_1pct", 2, "category_value_0042_payload"),
        ("nullable_hit_1pct", 3, "category_value_0042_payload"),
    ];

    let mut group = c.benchmark_group("dict_pushdown_utf8_eq");
    for &(name, col_idx, needle) in str_cases {
        let mask = ProjectionMask::leaves(parquet_schema, [col_idx]);
        let decoded_rows = run_query(
            &data,
            out_proj.clone(),
            RowFilter::new(vec![make_str_eq_filter(mask.clone(), needle, false)]),
        );
        let encoded_rows = run_query(
            &data,
            out_proj.clone(),
            RowFilter::new(vec![make_str_eq_filter(mask.clone(), needle, true)]),
        );
        assert_eq!(decoded_rows, encoded_rows);

        group.bench_with_input(BenchmarkId::new("decoded", name), &name, |b, _| {
            b.iter(|| {
                run_query(
                    &data,
                    out_proj.clone(),
                    RowFilter::new(vec![make_str_eq_filter(mask.clone(), needle, false)]),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("encoded", name), &name, |b, _| {
            b.iter(|| {
                run_query(
                    &data,
                    out_proj.clone(),
                    RowFilter::new(vec![make_str_eq_filter(mask.clone(), needle, true)]),
                )
            });
        });
    }
    group.finish();

    let int_cases: &[(&str, usize, i64)] = &[
        ("random_miss_0pct", 4, 999_999),
        ("random_hit_1pct", 4, 42),
        ("random_hit_50pct", 5, 1),
    ];

    let mut group = c.benchmark_group("dict_pushdown_int64_eq");
    for &(name, col_idx, needle) in int_cases {
        let mask = ProjectionMask::leaves(parquet_schema, [col_idx]);
        let decoded_rows = run_query(
            &data,
            out_proj.clone(),
            RowFilter::new(vec![make_i64_eq_filter(mask.clone(), needle, false)]),
        );
        let encoded_rows = run_query(
            &data,
            out_proj.clone(),
            RowFilter::new(vec![make_i64_eq_filter(mask.clone(), needle, true)]),
        );
        assert_eq!(decoded_rows, encoded_rows);

        group.bench_with_input(BenchmarkId::new("decoded", name), &name, |b, _| {
            b.iter(|| {
                run_query(
                    &data,
                    out_proj.clone(),
                    RowFilter::new(vec![make_i64_eq_filter(mask.clone(), needle, false)]),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("encoded", name), &name, |b, _| {
            b.iter(|| {
                run_query(
                    &data,
                    out_proj.clone(),
                    RowFilter::new(vec![make_i64_eq_filter(mask.clone(), needle, true)]),
                )
            });
        });
    }
    group.finish();

    // Cross-column AND: str_random = 'category_value_0042_payload' AND int_random = 42
    let mut group = c.benchmark_group("dict_pushdown_and");
    let str_mask = ProjectionMask::leaves(parquet_schema, [1]);
    let int_mask = ProjectionMask::leaves(parquet_schema, [4]);
    let needle_str = "category_value_0042_payload";
    let decoded_rows = run_query(
        &data,
        out_proj.clone(),
        RowFilter::new(vec![
            make_str_eq_filter(str_mask.clone(), needle_str, false),
            make_i64_eq_filter(int_mask.clone(), 42, false),
        ]),
    );
    let encoded_rows = run_query(
        &data,
        out_proj.clone(),
        RowFilter::new(vec![
            make_str_eq_filter(str_mask.clone(), needle_str, true),
            make_i64_eq_filter(int_mask.clone(), 42, true),
        ]),
    );
    assert_eq!(decoded_rows, encoded_rows);

    group.bench_function("decoded/utf8_and_int64", |b| {
        b.iter(|| {
            run_query(
                &data,
                out_proj.clone(),
                RowFilter::new(vec![
                    make_str_eq_filter(str_mask.clone(), needle_str, false),
                    make_i64_eq_filter(int_mask.clone(), 42, false),
                ]),
            )
        });
    });
    group.bench_function("encoded/utf8_and_int64", |b| {
        b.iter(|| {
            run_query(
                &data,
                out_proj.clone(),
                RowFilter::new(vec![
                    make_str_eq_filter(str_mask.clone(), needle_str, true),
                    make_i64_eq_filter(int_mask.clone(), 42, true),
                ]),
            )
        });
    });
    group.finish();
}

criterion_group!(benches, bench_encoded_pushdown);
criterion_main!(benches);
