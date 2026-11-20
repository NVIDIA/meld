// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s --check-prefix=LOWERED
// RUN: meld-run %s --table t.l=%S/Inputs/decimal-join-left.csv \
// RUN:   --table t.r=%S/Inputs/decimal-join-right.csv | FileCheck %s
// RUN: meld-run %s --table t.l=%S/Inputs/decimal-join-left.csv \
// RUN:   --table t.r=%S/Inputs/decimal-join-right.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// Joins paired by decimal keys. A 128-bit key is bucketed by its low word:
// the left's 184467440737095517.16 is 2^64 + 100 unscaled, sharing its
// bucket with 1.00, and only the condition tells them apart. A key of 9
// digits is held in 32 bits, the negative ones among them.

// LOWERED: meld_join_rows
// LOWERED: meld_join_rows

// CHECK: l_tag:
// CHECK: {{^}}      10{{,?$}}
// CHECK: {{^}}      30{{,?$}}
// CHECK: r_tag:
// CHECK: {{^}}      100{{,?$}}
// CHECK: {{^}}      200{{,?$}}

// CHECK: semi:
// CHECK: {{^}}      10{{,?$}}
// CHECK: {{^}}      20{{,?$}}

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @equal in @comparison "equal:any_any"

  meld.root names ["l_tag", "r_tag"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<!meld.decimal<38, 2>>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key", "r_tag"]
        : !meld.relation<!meld.decimal<38, 2>, i64>
    %paired = meld.cross_join %l, %r
        : !meld.relation<!meld.nullable<!meld.decimal<38, 2>>, i64>,
          !meld.relation<!meld.decimal<38, 2>, i64>
    %matched = meld.filter %paired {
    ^bb0(%lk: !meld.nullable<!meld.decimal<38, 2>>, %lt: i64, %rk: !meld.decimal<38, 2>,
         %rt: i64):
      %same = meld.call @equal(%lk, %rk)
          : (!meld.nullable<!meld.decimal<38, 2>>, !meld.decimal<38, 2>) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    }
    %tags = meld.project %matched {
    ^bb0(%lk: !meld.nullable<!meld.decimal<38, 2>>, %lt: i64, %rk: !meld.decimal<38, 2>,
         %rt: i64):
      meld.yield %lt, %rt : i64, i64
    } : !meld.relation<i64, i64>
    meld.yield %tags : !meld.relation<i64, i64>
  }

  meld.root names ["semi"] {
    %l = meld.named_table ["t", "l"] columns ["l_q", "l_tag"]
        : !meld.relation<!meld.decimal<9, 1>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_q"] : !meld.relation<!meld.decimal<9, 1>>
    %joined = meld.join left_semi %l, %r {
    ^bb0(%lq: !meld.decimal<9, 1>, %lt: i64, %rq: !meld.decimal<9, 1>):
      %same = meld.call @equal(%lq, %rq) : (!meld.decimal<9, 1>, !meld.decimal<9, 1>) -> i1
      meld.yield %same : i1
    } : !meld.relation<!meld.decimal<9, 1>, i64>, !meld.relation<!meld.decimal<9, 1>>
    %tags = meld.project %joined {
    ^bb0(%lq: !meld.decimal<9, 1>, %lt: i64):
      meld.yield %lt : i64
    } : !meld.relation<i64>
    meld.yield %tags : !meld.relation<i64>
  }
}
