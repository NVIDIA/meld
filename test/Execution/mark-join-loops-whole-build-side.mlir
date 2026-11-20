// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: not meld-run %s --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --whole-build-side t.r=rows,null-key-rows 2>&1 | FileCheck %s

// A mark join by a condition no table can be built for pairs each left row
// with every right row it is handed, and answers by those alone, so it is
// not run against one part of a build side.
// CHECK: Meld pairs the rows of 't.r' by loops, which do not answer by a whole build side

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @lt in @comparison "lt:any_any"

  meld.root names ["mark"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %r = meld.named_table ["t", "r"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_mark %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %rk: i64):
      %below = meld.call @lt(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %below : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64>
    %marks = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %m: !meld.nullable<i1>):
      meld.yield %m : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i1>>
    meld.yield %marks : !meld.relation<!meld.nullable<i1>>
  }
}
