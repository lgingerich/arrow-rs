// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Benchmarks comparing decoded [`ArrowPredicateFn`] evaluation against
//! [`PushdownExpr`] evaluation directly on encoded Parquet pages.

use std::sync::Arc;

use arrow::compute::kernels::cmp::eq;
use arrow_array::{ArrayRef, Int64Array, RecordBatch, Scalar, StringArray, StringViewArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main};
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowPredicateFn, ArrowReaderMetadata, ParquetRecordBatchReaderBuilder,
    PushdownExpr, RowFilter,
};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rand::{RngExt, SeedableRng, rngs::StdRng};

const NUM_ROWS: usize = 100_000;
const CARDINALITY: usize = 100;
const NEEDLE_STR: &str = "category_value_0042_payload";

struct BenchData {
    bytes: Bytes,
    metadata: ArrowReaderMetadata,
}

fn build_bench_data() -> BenchData {
    let mut rng = StdRng::seed_from_u64(42);
    let dict: Vec<String> = (0..CARDINALITY)
        .map(|i| format!("category_value_{i:04}_payload"))
        .collect();
    let run_len = NUM_ROWS / CARDINALITY;

    let str_random: Vec<&str> = (0..NUM_ROWS)
        .map(|_| dict[rng.random_range(0..CARDINALITY)].as_str())
        .collect();
    let str_clustered: Vec<&str> = (0..NUM_ROWS)
        .map(|i| dict[(i / run_len).min(CARDINALITY - 1)].as_str())
        .collect();
    let str_nullable: Vec<Option<&str>> = (0..NUM_ROWS)
        .map(|_| {
            (!rng.random_ratio(1, 10)).then(|| dict[rng.random_range(0..CARDINALITY)].as_str())
        })
        .collect();
    let int_random: Vec<i64> = (0..NUM_ROWS)
        .map(|_| rng.random_range(0..CARDINALITY as i64))
        .collect();
    let int_half: Vec<i64> = (0..NUM_ROWS).map(|_| rng.random_range(0..2)).collect();
    let str_view_random = StringViewArray::from(str_random.clone());

    let schema = Arc::new(Schema::new(vec![
        Field::new("payload", DataType::Int64, false),
        Field::new("str_random", DataType::Utf8, false),
        Field::new("str_clustered", DataType::Utf8, false),
        Field::new("str_nullable", DataType::Utf8, true),
        Field::new("int_random", DataType::Int64, false),
        Field::new("int_half", DataType::Int64, false),
        Field::new("str_view_random", DataType::Utf8View, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from((0..NUM_ROWS as i64).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(str_random)) as ArrayRef,
            Arc::new(StringArray::from(str_clustered)) as ArrayRef,
            Arc::new(StringArray::from(str_nullable)) as ArrayRef,
            Arc::new(Int64Array::from(int_random)) as ArrayRef,
            Arc::new(Int64Array::from(int_half)) as ArrayRef,
            Arc::new(str_view_random) as ArrayRef,
        ],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_dictionary_enabled(true)
        .set_data_page_row_count_limit(8_192)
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
    ParquetRecordBatchReaderBuilder::new_with_metadata(data.bytes.clone(), data.metadata.clone())
        .with_projection(projection)
        .with_row_filter(filter)
        .build()
        .unwrap()
        .map(|b| b.unwrap().num_rows())
        .sum()
}

fn str_eq(
    mask: ProjectionMask,
    needle: &'static str,
    is_view: bool,
    pushdown: bool,
) -> Box<dyn ArrowPredicate> {
    let pred = ArrowPredicateFn::new(mask, move |batch| {
        if is_view {
            eq(batch.column(0), &StringViewArray::new_scalar(needle))
        } else {
            eq(batch.column(0), &StringArray::new_scalar(needle))
        }
    });
    if pushdown {
        let arr: ArrayRef = if is_view {
            Arc::new(StringViewArray::from(vec![needle]))
        } else {
            Arc::new(StringArray::from(vec![needle]))
        };
        Box::new(pred.with_pushdown_expr(PushdownExpr::eq(Scalar::new(arr))))
    } else {
        Box::new(pred)
    }
}

fn i64_eq(mask: ProjectionMask, needle: i64, pushdown: bool) -> Box<dyn ArrowPredicate> {
    let pred = ArrowPredicateFn::new(mask, move |batch| {
        eq(batch.column(0), &Int64Array::new_scalar(needle))
    });
    if pushdown {
        let arr: ArrayRef = Arc::new(Int64Array::from(vec![needle]));
        Box::new(pred.with_pushdown_expr(PushdownExpr::eq(Scalar::new(arr))))
    } else {
        Box::new(pred)
    }
}

fn bench_pair(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    data: &BenchData,
    proj: &ProjectionMask,
    make_filter: impl Fn(bool) -> RowFilter,
) {
    assert_eq!(
        run_query(data, proj.clone(), make_filter(false)),
        run_query(data, proj.clone(), make_filter(true)),
    );
    for (label, pushdown) in [("decoded", false), ("encoded", true)] {
        group.bench_with_input(BenchmarkId::new(label, name), &name, |b, _| {
            b.iter(|| run_query(data, proj.clone(), make_filter(pushdown)));
        });
    }
}

fn bench_encoded_pushdown(c: &mut Criterion) {
    let data = build_bench_data();
    let ps = data.metadata.parquet_schema();
    let out_proj = ProjectionMask::leaves(ps, [0]);

    let mut group = c.benchmark_group("dict_pushdown_utf8_eq");
    for &(name, col, is_view, needle) in &[
        ("random_miss_0pct", 1, false, "not_in_dictionary"),
        ("random_hit_1pct", 1, false, NEEDLE_STR),
        ("clustered_hit_1pct", 2, false, NEEDLE_STR),
        ("nullable_hit_1pct", 3, false, NEEDLE_STR),
        ("utf8view_hit_1pct", 6, true, NEEDLE_STR),
    ] {
        let mask = ProjectionMask::leaves(ps, [col]);
        bench_pair(&mut group, name, &data, &out_proj, |pd| {
            RowFilter::new(vec![str_eq(mask.clone(), needle, is_view, pd)])
        });
    }
    group.finish();

    let mut group = c.benchmark_group("dict_pushdown_int64_eq");
    for &(name, col, needle) in &[
        ("random_miss_0pct", 4, 999_999),
        ("random_hit_1pct", 4, 42),
        ("random_hit_50pct", 5, 1),
    ] {
        let mask = ProjectionMask::leaves(ps, [col]);
        bench_pair(&mut group, name, &data, &out_proj, |pd| {
            RowFilter::new(vec![i64_eq(mask.clone(), needle, pd)])
        });
    }
    group.finish();

    let mut group = c.benchmark_group("dict_pushdown_and");
    let str_mask = ProjectionMask::leaves(ps, [1]);
    let null_mask = ProjectionMask::leaves(ps, [3]);
    let int_mask = ProjectionMask::leaves(ps, [4]);
    let half_mask = ProjectionMask::leaves(ps, [5]);
    bench_pair(&mut group, "utf8_and_int64", &data, &out_proj, |pd| {
        RowFilter::new(vec![
            str_eq(str_mask.clone(), NEEDLE_STR, false, pd),
            i64_eq(int_mask.clone(), 42, pd),
        ])
    });
    bench_pair(
        &mut group,
        "fragmented_50pct_then_utf8",
        &data,
        &out_proj,
        |pd| {
            RowFilter::new(vec![
                i64_eq(half_mask.clone(), 1, pd),
                str_eq(str_mask.clone(), NEEDLE_STR, false, pd),
            ])
        },
    );
    bench_pair(
        &mut group,
        "fragmented_50pct_then_nullable_utf8",
        &data,
        &out_proj,
        |pd| {
            RowFilter::new(vec![
                i64_eq(half_mask.clone(), 1, pd),
                str_eq(null_mask.clone(), NEEDLE_STR, false, pd),
            ])
        },
    );
    let both_proj = ProjectionMask::leaves(ps, [0, 5]);
    bench_pair(
        &mut group,
        "projected_filter_col_50pct",
        &data,
        &both_proj,
        |pd| RowFilter::new(vec![i64_eq(half_mask.clone(), 1, pd)]),
    );
    group.finish();
}

criterion_group!(benches, bench_encoded_pushdown);
criterion_main!(benches);
