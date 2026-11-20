// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/lineitem.csv --chunk-rows 2 --jobs 4 \
// RUN:   | FileCheck %s

// Choosing among the columns of an aggregation that groups by nothing,
// which is the same choice as over a grouped one with no keys to reach
// for: the measures come out in the order the root asks for, and a
// measure asked for twice comes out twice.
//
// The same ten rows of l_quantity as `aggregate.mlir`:
// 17, 36, 8, 28, 24, NULL, 5, 13, 41, 2. Nine of them are values, and
// they add to 174.

// CHECK: total: double
// CHECK: rows: int64 not null
// CHECK: total_again: double

// CHECK: total:
// CHECK: 174
// CHECK: rows:
// CHECK: 9
// CHECK: total_again:
// CHECK: 174

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["total", "rows", "total_again"] {
    %t = meld.named_table ["t"] columns ["l_quantity"]
        : !meld.relation<!meld.nullable<f64>>

    %summary = meld.aggregate %t keys {
    ^bb0(%quantity: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%quantity: !meld.nullable<f64>):
      %rows = meld.measure all @count(%quantity)
          : (!meld.nullable<f64>) -> i64
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %rows, %total : i64, !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>>

    %chosen = meld.project %summary {
    ^bb0(%rows: i64, %total: !meld.nullable<f64>):
      meld.yield %total, %rows, %total
          : !meld.nullable<f64>, i64, !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>, i64, !meld.nullable<f64>>

    meld.yield %chosen
        : !meld.relation<!meld.nullable<f64>, i64, !meld.nullable<f64>>
  }
}
