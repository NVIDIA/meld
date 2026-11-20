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

// Each kind of meld.join, by key: a left row is run against the right rows
// its key may equal, and what it answers with is decided past them. The
// left's keys are 1, 2, NULL and 4; the right's 1, 1, 4 and 5.
//
// A left join answers with each pair and with the left rows nothing
// matched, padded with NULLs. Semi keeps the rows with a match, anti the
// others, and a NULL key is the anti's: its condition is never true.

// CHECK: r_key: int64{{$}}
// CHECK: r_tag: int64{{$}}
// CHECK: l_key:
// CHECK: {{^}}      1{{,?$}}
// CHECK: {{^}}      1{{,?$}}
// CHECK: {{^}}      2{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      4{{,?$}}
// CHECK: r_tag:
// CHECK: {{^}}      100{{,?$}}
// CHECK: {{^}}      101{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      400{{,?$}}

// CHECK: semi:
// CHECK: {{^}}      10{{,?$}}
// CHECK: {{^}}      40{{,?$}}

// CHECK: anti:
// CHECK: {{^}}      20{{,?$}}
// CHECK: {{^}}      30{{,?$}}

// A mark is true where a row matched. Where none did it is false, unless
// the condition was NULL of some pair, which makes it NULL: the NULL key's
// mark, and with a NULL among the right's keys every unmatched row's. The
// table leaves those rows out, so it is told how many there were.
// CHECK: mark: bool
// CHECK: {{^}}      true{{,?$}}
// CHECK: {{^}}      false{{,?$}}
// CHECK: {{^}}      null{{,?$}}
// CHECK: {{^}}      true{{,?$}}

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
    %r = meld.named_table ["t", "r"] columns ["r_key", "r_tag"]
        : !meld.relation<i64, i64>
    %joined = meld.join left %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64, %rt: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<i64, i64>
    meld.yield %joined : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<i64>,
                                        !meld.nullable<i64>>
  }

  meld.root names ["semi"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_semi %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<i64>
    %tags = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64):
      meld.yield %lt : i64
    } : !meld.relation<i64>
    meld.yield %tags : !meld.relation<i64>
  }

  meld.root names ["anti"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key"] : !meld.relation<i64>
    %joined = meld.join left_anti %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<i64>
    %tags = meld.project %joined {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64):
      meld.yield %lt : i64
    } : !meld.relation<i64>
    meld.yield %tags : !meld.relation<i64>
  }

  meld.root names ["mark"] {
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

  meld.root names ["mark_null"] {
    %l = meld.named_table ["t", "l"] columns ["l_key"] : !meld.relation<!meld.nullable<i64>>
    %r = meld.named_table ["t", "rn"] columns ["r_key"]
        : !meld.relation<!meld.nullable<i64>>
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
