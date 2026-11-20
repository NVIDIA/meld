// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit --verify-diagnostics

// Beside its key the condition asks the tags be less, so a pair the table
// skips is NULL where a key is NULL and false otherwise. The table cannot
// tell those apart, and a mark answers them differently.

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @boolean
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.function @equal in @comparison "equal:i64_i64"
  meld.function @lt in @comparison "lt:i64_i64"
  meld.function @and in @boolean "and:bool"

  meld.root names ["l_key", "l_tag", "mark"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %r = meld.named_table ["t", "r"] columns ["r_key", "r_tag"]
        : !meld.relation<i64, i64>
    // expected-error @+1 {{no lowering for a mark join by key whose condition can be NULL other than by its one key}}
    %joined = meld.join left_mark %l, %r {
    ^bb0(%lk: !meld.nullable<i64>, %lt: i64, %rk: i64, %rt: i64):
      %same = meld.call @equal(%lk, %rk) : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      %less = meld.call @lt(%lt, %rt) : (i64, i64) -> i1
      %both = meld.call @and(%same, %less) : (!meld.nullable<i1>, i1) -> !meld.nullable<i1>
      meld.yield %both : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>, i64>, !meld.relation<i64, i64>
    meld.yield %joined : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<i1>>
  }
}
