// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.rn=%S/Inputs/join-right-null.csv | FileCheck %s
// RUN: meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.rn=%S/Inputs/join-right-null.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// The joins of join-kinds.mlir whose right side is no scan, so no table
// is built over it and each left row runs against all of its rows. The
// answers are the same.

// CHECK: r_tag:
// CHECK: {{^}}      100{{,?$}}
// CHECK: {{^}}      101{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      400{{,?$}}

// CHECK: mark_null: bool
// CHECK: {{^}}      true{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      null{{,?$}}

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["l_key", "l_tag", "r_key", "r_tag"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %scanned = meld.named_table ["t", "r"] columns ["r_tag", "r_key"]
        : !meld.relation<i64, i64>
    %r = meld.project %scanned {
    ^bb0(%rt: i64, %rk: i64):
      meld.yield %rk, %rt : i64, i64
    } : !meld.relation<i64, i64>
    %joined = meld.join left %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64, %rt: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<i64, i64>
    meld.yield %joined : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<i64>,
                                        !meld.nullable<i64>>
  }

  meld.root names ["mark_null"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %scanned = meld.named_table ["t", "rn"] columns ["r_tag", "r_key"]
        : !meld.relation<i64, !meld.nullable<i64>>
    %r = meld.project %scanned {
    ^bb0(%rt: i64, %rk: !meld.nullable<i64>):
      meld.yield %rk : !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>>
    %joined = meld.join left_mark %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %rk: !meld.nullable<i64>):
      %same = meld.call @equal(%lk, %rk)
          : (!meld.nullable<i64>, !meld.nullable<i64>) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<!meld.nullable<i64>>
    %marks = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %m: !meld.nullable<i1>):
      meld.yield %m : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i1>>
    meld.yield %marks : !meld.relation<!meld.nullable<i1>>
  }
}
