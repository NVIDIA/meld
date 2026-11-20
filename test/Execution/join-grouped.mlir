// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv | FileCheck %s
// RUN: meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv --chunk-rows 1 --jobs 4 | FileCheck %s
// RUN: %if cuda %{ meld-run %s --target gpu --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv | FileCheck %s %}
// RUN: %if cuda %{ meld-run %s --target gpu --device-inputs \
// RUN:   --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv | FileCheck %s %}

// Grouping what a join by key answers, through a projection, in the root
// that probes: each kind, on the CPU and on the GPU. The left's keys are
// 1, 2, NULL and 4, its tags 10, 20, 30 and 40; the right's keys 1, 1, 4
// and 5, its tags 100, 101, 400 and 500.

// An inner join pairs the left's 1 twice and its 4 once.
// CHECK:      {{^}}inner_key:{{$}}
// CHECK:      1,
// CHECK-NEXT: 4
// CHECK-NEXT: ]
// CHECK:      {{^}}inner_pairs:{{$}}
// CHECK:      2,
// CHECK-NEXT: 1
// CHECK-NEXT: ]
// CHECK:      {{^}}inner_tags:{{$}}
// CHECK:      201,
// CHECK-NEXT: 400
// CHECK-NEXT: ]

// A semi join keeps the left's 1 and 4, once each.
// CHECK:      {{^}}semi_key:{{$}}
// CHECK:      1,
// CHECK-NEXT: 4
// CHECK-NEXT: ]
// CHECK:      {{^}}semi_rows:{{$}}
// CHECK:      1,
// CHECK-NEXT: 1
// CHECK-NEXT: ]
// CHECK:      {{^}}semi_tags:{{$}}
// CHECK:      10,
// CHECK-NEXT: 40
// CHECK-NEXT: ]

// A left join answers the 1's two pairs, the 4's one, and the 2 and the
// NULL once each, padded, which count none of the right's tags.
// CHECK:      {{^}}left_key:{{$}}
// CHECK:      1,
// CHECK-NEXT: 2,
// CHECK-NEXT: 4,
// CHECK-NEXT: null
// CHECK-NEXT: ]
// CHECK:      {{^}}left_rows:{{$}}
// CHECK:      2,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1
// CHECK-NEXT: ]
// CHECK:      {{^}}left_matched:{{$}}
// CHECK:      2,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 0
// CHECK-NEXT: ]

// An anti join keeps the 2 and the NULL.
// CHECK:      {{^}}anti_key:{{$}}
// CHECK:      2,
// CHECK-NEXT: null
// CHECK-NEXT: ]
// CHECK:      {{^}}anti_tags:{{$}}
// CHECK:      20,
// CHECK-NEXT: 30
// CHECK-NEXT: ]

// A mark join marks the 1 and the 4 true, the 2 false, and the NULL NULL.
// CHECK:      {{^}}mark:{{$}}
// CHECK:      false,
// CHECK-NEXT: true,
// CHECK-NEXT: null
// CHECK-NEXT: ]
// CHECK:      {{^}}mark_rows:{{$}}
// CHECK:      1,
// CHECK-NEXT: 2,
// CHECK-NEXT: 1
// CHECK-NEXT: ]
// CHECK:      {{^}}mark_tags:{{$}}
// CHECK:      20,
// CHECK-NEXT: 50,
// CHECK-NEXT: 30
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @equal in @comparison "equal:i64_i64"
  meld.function @sum in @arithmetic "sum:i64"
  meld.function @count in @aggregate "count:"
  meld.function @count_of in @aggregate "count:any"

  meld.root names ["inner_key", "inner_pairs", "inner_tags"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key", "r_tag"] : !meld.relation<i64, i64>
    %paired = meld.cross_join %l, %r
        : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<i64, i64>
    %matched = meld.filter %paired {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64, %rt: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    }
    %projected = meld.project %matched {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64, %rt: i64):
      meld.yield %lk, %rt : !meld.nullable<i64>, i64
    } : !meld.relation<!meld.nullable<i64>, i64>
    %grouped = meld.aggregate %projected keys {
    ^bb0(%lk: !meld.nullable<i64>, %rt: i64):
      meld.yield %lk : !meld.nullable<i64>
    } measures {
    ^bb0(%lk: !meld.nullable<i64>, %rt: i64):
      %pairs = meld.measure all @count() : () -> i64
      %tags = meld.measure all @sum(%rt) : (i64) -> !meld.nullable<i64>
      meld.yield %pairs, %tags : i64, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<i64>>
    %ordered = meld.sort %grouped {
    ^bb0(%key: !meld.nullable<i64>, %pairs: i64, %tags: !meld.nullable<i64>):
      meld.yield %key : !meld.nullable<i64>
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<i64>>
  }

  meld.root names ["semi_key", "semi_rows", "semi_tags"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_semi %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<i64>
    %projected = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64):
      meld.yield %lt, %lk : i64, !meld.nullable<i64>
    } : !meld.relation<i64, !meld.nullable<i64>>
    %grouped = meld.aggregate %projected keys {
    ^bb0(%lt: i64, %lk: !meld.nullable<i64>):
      meld.yield %lk : !meld.nullable<i64>
    } measures {
    ^bb0(%lt: i64, %lk: !meld.nullable<i64>):
      %rows = meld.measure all @count() : () -> i64
      %tags = meld.measure all @sum(%lt) : (i64) -> !meld.nullable<i64>
      meld.yield %rows, %tags : i64, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<i64>>
    %ordered = meld.sort %grouped {
    ^bb0(%key: !meld.nullable<i64>, %rows: i64, %tags: !meld.nullable<i64>):
      meld.yield %key : !meld.nullable<i64>
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<i64>>
  }

  meld.root names ["left_key", "left_rows", "left_matched"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %r = meld.named_table ["t", "r"] columns ["r_key", "r_tag"] : !meld.relation<i64, i64>
    %joined = meld.join left %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %rk: i64, %rt: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64, i64>
    %projected = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %rk: !meld.nullable<i64>, %rt: !meld.nullable<i64>):
      meld.yield %lk, %rt : !meld.nullable<i64>, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>>
    %grouped = meld.aggregate %projected keys {
    ^bb0(%lk: !meld.nullable<i64>, %rt: !meld.nullable<i64>):
      meld.yield %lk : !meld.nullable<i64>
    } measures {
    ^bb0(%lk: !meld.nullable<i64>, %rt: !meld.nullable<i64>):
      %rows = meld.measure all @count() : () -> i64
      %matched = meld.measure all @count_of(%rt) : (!meld.nullable<i64>) -> i64
      meld.yield %rows, %matched : i64, i64
    } : !meld.relation<!meld.nullable<i64>, i64, i64>
    %ordered = meld.sort %grouped {
    ^bb0(%key: !meld.nullable<i64>, %rows: i64, %matched: i64):
      meld.yield %key : !meld.nullable<i64>
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<!meld.nullable<i64>, i64, i64>
  }

  meld.root names ["anti_key", "anti_tags"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_anti %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<i64>
    %grouped = meld.aggregate %joined keys {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64):
      meld.yield %lk : !meld.nullable<i64>
    } measures {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64):
      %tags = meld.measure all @sum(%lt) : (i64) -> !meld.nullable<i64>
      meld.yield %tags : !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>>
    %ordered = meld.sort %grouped {
    ^bb0(%key: !meld.nullable<i64>, %tags: !meld.nullable<i64>):
      meld.yield %key : !meld.nullable<i64>
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>>
  }

  meld.root names ["mark", "mark_rows", "mark_tags"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_mark %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<i64>
    %grouped = meld.aggregate %joined keys {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %m: !meld.nullable<i1>):
      meld.yield %m : !meld.nullable<i1>
    } measures {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %m: !meld.nullable<i1>):
      %rows = meld.measure all @count() : () -> i64
      %tags = meld.measure all @sum(%lt) : (i64) -> !meld.nullable<i64>
      meld.yield %rows, %tags : i64, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i1>, i64, !meld.nullable<i64>>
    %ordered = meld.sort %grouped {
    ^bb0(%m: !meld.nullable<i1>, %rows: i64, %tags: !meld.nullable<i64>):
      meld.yield %m : !meld.nullable<i1>
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<!meld.nullable<i1>, i64, !meld.nullable<i64>>
  }
}
