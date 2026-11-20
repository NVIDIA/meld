// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.e=%S/Inputs/join-right-empty.csv | FileCheck %s

// Grouping what a join answers against a right side of no rows. A left
// join answers each left row once, padded; an anti join keeps each; a mark
// join marks each false. A group table is sized for the pairs a launch can
// make, and an empty right makes none, so these rows are what it has to
// count as well: one a left row, whether the join is by key or by loops.

// CHECK:      left_key:
// CHECK:      1,
// CHECK-NEXT: 2,
// CHECK-NEXT: 4,
// CHECK-NEXT: null
// CHECK:      left_rows:
// CHECK:      1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1
// CHECK-NEXT: ]

// CHECK:      loops_key:
// CHECK:      1,
// CHECK-NEXT: 2,
// CHECK-NEXT: 4,
// CHECK-NEXT: null
// CHECK:      loops_rows:
// CHECK:      1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1
// CHECK-NEXT: ]

// CHECK:      anti_key:
// CHECK:      1,
// CHECK-NEXT: 2,
// CHECK-NEXT: 4,
// CHECK-NEXT: null
// CHECK:      anti_rows:
// CHECK:      1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1
// CHECK-NEXT: ]

// CHECK:      {{^}}mark:{{$}}
// CHECK-NEXT: [
// CHECK-NEXT:   [
// CHECK-NEXT:     false
// CHECK-NEXT:   ]
// CHECK-NEXT: ]
// CHECK:      {{^}}mark_rows:{{$}}
// CHECK-NEXT: [
// CHECK-NEXT:   [
// CHECK-NEXT:     4
// CHECK-NEXT:   ]
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @equal in @comparison "equal:i64_i64"
  meld.function @count in @aggregate "count:"

  meld.root names ["left_key", "left_rows"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %e = meld.named_table ["t", "e"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left %l, %e {
    ^bb0(%lk: !meld.nullable<i64>, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64>
    %counted = meld.aggregate %joined keys {
    ^bb0(%lk: !meld.nullable<i64>, %rk: !meld.nullable<i64>):
      meld.yield %lk : !meld.nullable<i64>
    } measures {
    ^bb0(%lk: !meld.nullable<i64>, %rk: !meld.nullable<i64>):
      %rows = meld.measure all @count() : () -> i64
      meld.yield %rows : i64
    } : !meld.relation<!meld.nullable<i64>, i64>
    %ordered = meld.sort %counted {
    ^bb0(%key: !meld.nullable<i64>, %rows: i64):
      meld.yield %key : !meld.nullable<i64>
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<!meld.nullable<i64>, i64>
  }

  // The right is no scan, so no table is built over it.
  meld.root names ["loops_key", "loops_rows"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %scanned = meld.named_table ["t", "e"] columns ["r_tag", "r_key"] : !meld.relation<i64, i64>
    %e = meld.project %scanned {
    ^bb0(%rt: i64, %rk: i64):
      meld.yield %rk : i64
    } : !meld.relation<i64>
    %joined = meld.join left %l, %e {
    ^bb0(%lk: !meld.nullable<i64>, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64>
    %counted = meld.aggregate %joined keys {
    ^bb0(%lk: !meld.nullable<i64>, %rk: !meld.nullable<i64>):
      meld.yield %lk : !meld.nullable<i64>
    } measures {
    ^bb0(%lk: !meld.nullable<i64>, %rk: !meld.nullable<i64>):
      %rows = meld.measure all @count() : () -> i64
      meld.yield %rows : i64
    } : !meld.relation<!meld.nullable<i64>, i64>
    %ordered = meld.sort %counted {
    ^bb0(%key: !meld.nullable<i64>, %rows: i64):
      meld.yield %key : !meld.nullable<i64>
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<!meld.nullable<i64>, i64>
  }

  meld.root names ["anti_key", "anti_rows"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %e = meld.named_table ["t", "e"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_anti %l, %e {
    ^bb0(%lk: !meld.nullable<i64>, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64>
    %counted = meld.aggregate %joined keys {
    ^bb0(%lk: !meld.nullable<i64>):
      meld.yield %lk : !meld.nullable<i64>
    } measures {
    ^bb0(%lk: !meld.nullable<i64>):
      %rows = meld.measure all @count() : () -> i64
      meld.yield %rows : i64
    } : !meld.relation<!meld.nullable<i64>, i64>
    %ordered = meld.sort %counted {
    ^bb0(%key: !meld.nullable<i64>, %rows: i64):
      meld.yield %key : !meld.nullable<i64>
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<!meld.nullable<i64>, i64>
  }

  meld.root names ["mark", "mark_rows"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %e = meld.named_table ["t", "e"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_mark %l, %e {
    ^bb0(%lk: !meld.nullable<i64>, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64>
    %counted = meld.aggregate %joined keys {
    ^bb0(%lk: !meld.nullable<i64>, %m: !meld.nullable<i1>):
      meld.yield %m : !meld.nullable<i1>
    } measures {
    ^bb0(%lk: !meld.nullable<i64>, %m: !meld.nullable<i1>):
      %rows = meld.measure all @count() : () -> i64
      meld.yield %rows : i64
    } : !meld.relation<!meld.nullable<i1>, i64>
    meld.yield %counted : !meld.relation<!meld.nullable<i1>, i64>
  }
}
