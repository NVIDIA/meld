// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit --mlir-use-nameloc-as-prefix | FileCheck %s
// RUN: meld-opt %s --meld-to-execution-unit --mlir-use-nameloc-as-prefix \
// RUN:   | FileCheck %s --check-prefix=PARTS
// RUN: meld-opt %s --meld-to-execution-unit --mlir-print-debuginfo \
// RUN:   | FileCheck %s --check-prefix=CHAIN

// Every measure in an aggregation folds into the loop's carried values, and
// all of those folds look alike: a call to a fold shared by every measure of
// its aggregate and type, answering with results numbered by position.
// Naming the call after the measure it serves says which running total each
// result belongs to, so a body folding three measures reads as three folds.
//
// The names print under `--mlir-use-nameloc-as-prefix`, and the locations
// they hang on lead back to the measure in the plan that asked for the fold.

// CHECK-LABEL: func.func @meld_unit_0(
// CHECK: scf.for
// CHECK: scf.for
// CHECK-SAME: iter_args(%[[TOTAL:[^ ]*]] = %{{[^,]*}}, %[[SUM_SEEN:[^ ]*]] = %{{[^,]*}},
// CHECK-SAME: %[[ROWS:[^ ]*]] = %{{[^,]*}}, %[[LOWEST:[^ ]*]] = %{{[^,]*}},
// CHECK-SAME: %[[MIN_SEEN:[^)]*]] = %{{[^)]*}})

// A NULL is not a value, so it counts for nothing: the sum folds the row in
// only where the row has one.
// CHECK: %[[COUNTS:sum.counts]] = arith.xori
// CHECK: %sum:2 = func.call @meld_fold_sum_f64(%[[TOTAL]], %[[SUM_SEEN]], %{{[^,]*}}, %[[COUNTS]])

// A count is over rows rather than values, so every row counts, and what
// says so is a constant, which keeps the name `arith` gives it: `%true` says
// what it is, where `%count.counts` would not.
// CHECK: %count = func.call @meld_fold_count_i64(%[[ROWS]], %{{true[0-9_]*}})
// CHECK: %min:2 = func.call @meld_fold_min_i64(%[[LOWEST]], %[[MIN_SEEN]],
// CHECK: scf.yield %sum#0, %sum#1, %count, %min#0, %min#1

// The fold a call goes to serves every measure of its aggregate and type,
// so the parts of it are named after their part and not after a measure.
// The one a count adds is a constant, and names itself.
// PARTS-LABEL: func.func private @meld_fold_min_i64
// PARTS: %[[AGAINST:candidate.against]] = arith.minsi %arg0, %arg2
// PARTS: %[[LOWER:candidate]] = arith.select %arg1, %[[AGAINST]], %arg2
// PARTS: %[[FOLDED:[0-9]+]] = arith.select %arg3, %[[LOWER]], %arg0
// PARTS: %seen = arith.ori %arg1, %arg3
// PARTS: return %[[FOLDED]], %seen

// PARTS-LABEL: func.func private @meld_fold_count_i64
// PARTS: %[[ONE:c1_i64[0-9_]*]] = arith.constant 1 : i64
// PARTS: %candidate = arith.addi %arg0, %[[ONE]]

// PARTS-LABEL: func.func private @meld_fold_sum_f64
// PARTS: %candidate = arith.addf %arg0, %arg2
// PARTS: %seen = arith.ori %arg1, %arg3

// Under each name is the measure it came from, which is what the name is
// there to be traced back to.
// CHAIN-DAG: #[[SUM_SOURCE:loc[0-9]*]] = loc({{.*}}:[[#@LINE+25]]:{{[0-9]+}})
// CHAIN-DAG: #[[COUNT_SOURCE:loc[0-9]*]] = loc({{.*}}:[[#@LINE+26]]:{{[0-9]+}})
// CHAIN-DAG: #[[MIN_SOURCE:loc[0-9]*]] = loc({{.*}}:[[#@LINE+26]]:{{[0-9]+}})
// CHAIN-DAG: #[[SUM:loc[0-9]*]] = loc("sum"(#[[SUM_SOURCE]]))
// CHAIN-DAG: #[[COUNT:loc[0-9]*]] = loc("count"(#[[COUNT_SOURCE]]))
// CHAIN-DAG: #[[MIN:loc[0-9]*]] = loc("min"(#[[MIN_SOURCE]]))
// CHAIN-DAG: loc("sum.counts"(#[[SUM]]))
// CHAIN-DAG: #[[CANDIDATE:loc[0-9]*]] = loc("candidate")
// CHAIN-DAG: loc("seen")
// CHAIN-DAG: loc("candidate.against"(#[[CANDIDATE]]))

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:"
  meld.function @min in @arithmetic "min:i64"

  meld.root names ["revenue", "orders", "cheapest"] {
    %lineitem = meld.named_table ["lineitem"] columns ["price", "key"]
        : !meld.relation<!meld.nullable<f64>, i64>
    %totals = meld.aggregate %lineitem keys {
    ^bb0(%price: !meld.nullable<f64>, %key: i64):
      meld.yield
    } measures {
    ^bb0(%price: !meld.nullable<f64>, %key: i64):
      %revenue = meld.measure all @sum(%price)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %orders = meld.measure all @count() : () -> i64
      %cheapest = meld.measure all @min(%key) : (i64) -> !meld.nullable<i64>
      meld.yield %revenue, %orders, %cheapest
          : !meld.nullable<f64>, i64, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<f64>, i64, !meld.nullable<i64>>
    meld.yield %totals : !meld.relation<!meld.nullable<f64>, i64, !meld.nullable<i64>>
  }
}
