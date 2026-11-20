// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.e=%S/Inputs/join-right-empty.csv \
// RUN:   --whole-build-side t.r=rows,null-key-rows \
// RUN:   --whole-build-side t.e=rows | FileCheck %s
// RUN: meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.e=%S/Inputs/join-right-empty.csv \
// RUN:   --whole-build-side t.r=rows,null-key-rows \
// RUN:   --whole-build-side t.e=rows --chunk-rows 1 --jobs 4 | FileCheck %s

// Only a table a join reads on its right is one part of a build side,
// and a row with a NULL key is a row: meld-run refuses a flag saying
// otherwise of either.
// RUN: not meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.e=%S/Inputs/join-right-empty.csv \
// RUN:   --whole-build-side t.l=rows 2>&1 | FileCheck %s --check-prefix=PROBED
// RUN: not meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.e=%S/Inputs/join-right-empty.csv \
// RUN:   --whole-build-side t.e=null-key-rows 2>&1 | FileCheck %s --check-prefix=NO-ROWS

// PROBED: meld-run: --whole-build-side names 't.l', which no join reads on its right
// NO-ROWS: meld-run: expected --whole-build-side <name>=rows[,null-key-rows] or <name>=none, got 't.e=null-key-rows'

// A mark join against one part of a build side answers NULL as the whole
// would. The left's keys are 1, 2, NULL and 4.
//
// The part holds 1, 1, 4 and 5, and the whole a NULL key besides: a row
// matching nothing compared NULL with it.
// CHECK: part: bool
// CHECK: {{^}}      true{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      true{{,?$}}

// The part holds nothing, and the whole some row: only the NULL key
// compared NULL with it.
// CHECK: empty_part: bool
// CHECK: {{^}}      false{{,?$}}
// CHECK: {{^}}      false{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      false{{,?$}}

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["part"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %r = meld.named_table ["t", "r"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_mark %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64>
    %marks = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %m: !meld.nullable<i1>):
      meld.yield %m : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i1>>
    meld.yield %marks : !meld.relation<!meld.nullable<i1>>
  }

  meld.root names ["empty_part"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %r = meld.named_table ["t", "e"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_mark %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64>
    %marks = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %m: !meld.nullable<i1>):
      meld.yield %m : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i1>>
    meld.yield %marks : !meld.relation<!meld.nullable<i1>>
  }
}
