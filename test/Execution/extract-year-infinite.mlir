// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.orders=%S/Inputs/order-dates.csv | FileCheck %s
// RUN: meld-run %s --table tpch.orders=%S/Inputs/order-dates.csv \
// RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s

// DuckDB holds its infinities as the last day a date holds and its negation,
// and answers NULL for the year of either, so counting the years of each
// over the nine orders counts none. The day before the last is a date like
// any other, and so are the eight dates the orders have.

// CHECK: ----
// CHECK: infinity:
// CHECK: 0
// CHECK: minus_infinity:
// CHECK: 0
// CHECK: before_infinity:
// CHECK: 9
// CHECK: ordered:
// CHECK: 8

meld.plan version "0.99.0" {
  meld.extension_urn @datetime
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_datetime.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @extract in @datetime "extract:req_date"
  meld.function @count in @aggregate "count:any"

  meld.root names ["infinity", "minus_infinity", "before_infinity", "ordered"] {
    %orders = meld.named_table ["tpch", "orders"] columns ["o_orderdate"]
        : !meld.relation<!meld.nullable<!meld.date>>

    %years = meld.project %orders {
    ^bb0(%date: !meld.nullable<!meld.date>):
      %infinity = meld.literal #meld.date<"5881580-07-11">
      %minus_infinity = meld.literal #meld.date<"-5877641-06-24">
      %before_infinity = meld.literal #meld.date<"5881580-07-10">
      %a = meld.call @extract(YEAR, %infinity) : (!meld.date) -> !meld.nullable<i64>
      %b = meld.call @extract(YEAR, %minus_infinity) : (!meld.date) -> !meld.nullable<i64>
      %c = meld.call @extract(YEAR, %before_infinity) : (!meld.date) -> !meld.nullable<i64>
      %d = meld.call @extract(YEAR, %date)
          : (!meld.nullable<!meld.date>) -> !meld.nullable<i64>
      meld.yield %a, %b, %c, %d
          : !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>,
                       !meld.nullable<i64>>

    %counted = meld.aggregate %years keys {
    ^bb0(%a: !meld.nullable<i64>, %b: !meld.nullable<i64>, %c: !meld.nullable<i64>,
         %d: !meld.nullable<i64>):
      meld.yield
    } measures {
    ^bb0(%a: !meld.nullable<i64>, %b: !meld.nullable<i64>, %c: !meld.nullable<i64>,
         %d: !meld.nullable<i64>):
      %ca = meld.measure all @count(%a) : (!meld.nullable<i64>) -> i64
      %cb = meld.measure all @count(%b) : (!meld.nullable<i64>) -> i64
      %cc = meld.measure all @count(%c) : (!meld.nullable<i64>) -> i64
      %cd = meld.measure all @count(%d) : (!meld.nullable<i64>) -> i64
      meld.yield %ca, %cb, %cc, %cd : i64, i64, i64, i64
    } : !meld.relation<i64, i64, i64, i64>

    meld.yield %counted : !meld.relation<i64, i64, i64, i64>
  }
}
