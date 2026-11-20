// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv | FileCheck %s
// RUN: meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv --chunk-rows 1 --jobs 4 | FileCheck %s

// TPC-H Q13's shape: each left row counted with the right rows its key
// matches, the left join's padding row for one matching none. The left's
// keys are 1, 2, NULL and 4; the right's 1, 1, 4 and 5.
//
// COUNT(r_tag) skips the padding's NULL, so a key matching nothing counts
// 0; COUNT(*) counts the padding row, so 1. The NULL key matches nothing
// and is a group of its own. Split into chunks of a row, each side is read
// whole all the same: a group is counted over every chunk of both.

// CHECK:      key:
// CHECK:      1,
// CHECK-NEXT: 2,
// CHECK-NEXT: 4,
// CHECK-NEXT: null
// CHECK:      matched:
// CHECK:      2,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 0
// CHECK:      rows:
// CHECK:      2,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @equal in @comparison "equal:i64_i64"
  meld.function @count in @aggregate "count:any"
  meld.function @count_rows in @aggregate "count:"

  meld.root names ["key", "matched", "rows"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %r = meld.named_table ["t", "r"] columns ["r_key", "r_tag"] : !meld.relation<i64, i64>
    %joined = meld.join left %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %rk: i64, %rt: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64, i64>
    %counted = meld.aggregate %joined keys {
    ^bb0(%lk: !meld.nullable<i64>, %rk: !meld.nullable<i64>, %rt: !meld.nullable<i64>):
      meld.yield %lk : !meld.nullable<i64>
    } measures {
    ^bb0(%lk: !meld.nullable<i64>, %rk: !meld.nullable<i64>, %rt: !meld.nullable<i64>):
      %matched = meld.measure all @count(%rt) : (!meld.nullable<i64>) -> i64
      %rows = meld.measure all @count_rows() : () -> i64
      meld.yield %matched, %rows : i64, i64
    } : !meld.relation<!meld.nullable<i64>, i64, i64>
    %ordered = meld.sort %counted {
    ^bb0(%key: !meld.nullable<i64>, %matched: i64, %rows: i64):
      meld.yield %key : !meld.nullable<i64>
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<!meld.nullable<i64>, i64, i64>
  }
}
