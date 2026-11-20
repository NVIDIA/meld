// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t.l=%S/Inputs/null-safe-left.csv \
// RUN:   --table t.r=%S/Inputs/null-safe-right.csv | FileCheck %s
// RUN: meld-run %s --table t.l=%S/Inputs/null-safe-left.csv \
// RUN:   --table t.r=%S/Inputs/null-safe-right.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// Joins on `is_not_distinct_from`, which pairs a NULL key with a NULL one.
// The left's keys are 0, 1, NULL and 2; the right's NULL, 1 and 0. A NULL
// is hashed as zero, so the 0s and the NULLs share a bucket, and only the
// condition tells them apart.

// CHECK: l_tag:
// CHECK: {{^}}      10{{,?$}}
// CHECK: {{^}}      20{{,?$}}
// CHECK: {{^}}      30{{,?$}}
// CHECK: r_tag:
// CHECK: {{^}}      300{{,?$}}
// CHECK: {{^}}      200{{,?$}}
// CHECK: {{^}}      100{{,?$}}

// CHECK: semi:
// CHECK: {{^}}      10{{,?$}}
// CHECK: {{^}}      20{{,?$}}
// CHECK: {{^}}      30{{,?$}}

// Never NULL, whatever the keys.
// CHECK: mark: bool
// CHECK: {{^}}      true{{,?$}}
// CHECK: {{^}}      true{{,?$}}
// CHECK: {{^}}      true{{,?$}}
// CHECK: {{^}}      false{{,?$}}

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @same in @comparison "is_not_distinct_from:any_any"

  meld.root names ["l_key", "l_tag", "r_key", "r_tag"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key", "r_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %paired = meld.cross_join %l, %r
        : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<!meld.nullable<i64>, i64>
    %matched = meld.filter %paired {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: !meld.nullable<i64>, %rt: i64):
      %same = meld.call @same(%lk, %rk) : (!meld.nullable<i64>, !meld.nullable<i64>) -> i1
      meld.yield %same : i1
    }
    meld.yield %matched
        : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<i64>, i64>
  }

  meld.root names ["semi"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key"] : !meld.relation<!meld.nullable<i64>>
    %joined = meld.join left_semi %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: !meld.nullable<i64>):
      %same = meld.call @same(%lk, %rk) : (!meld.nullable<i64>, !meld.nullable<i64>) -> i1
      meld.yield %same : i1
    } : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<!meld.nullable<i64>>
    %tags = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64):
      meld.yield %lt : i64
    } : !meld.relation<i64>
    meld.yield %tags : !meld.relation<i64>
  }

  meld.root names ["mark"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %r = meld.named_table ["t", "r"] columns ["r_key"] : !meld.relation<!meld.nullable<i64>>
    %joined = meld.join left_mark %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %rk: !meld.nullable<i64>):
      %same = meld.call @same(%lk, %rk) : (!meld.nullable<i64>, !meld.nullable<i64>) -> i1
      meld.yield %same : i1
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<!meld.nullable<i64>>
    %marks = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %m: !meld.nullable<i1>):
      meld.yield %m : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i1>>
    meld.yield %marks : !meld.relation<!meld.nullable<i1>>
  }
}
