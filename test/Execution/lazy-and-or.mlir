// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/lazy-and-or.csv | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/lazy-and-or.csv --chunk-rows 1 --jobs 3 \
// RUN:   | FileCheck %s
// RUN: not meld-run %s --table t=%S/Inputs/lazy-and-or-null.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/lazy-and-or-unsettled.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: %if cuda %{ meld-run %s --target gpu --table t=%S/Inputs/lazy-and-or.csv \
// RUN:   | FileCheck %s %}
// RUN: %if cuda %{ not meld-run %s --target gpu --table t=%S/Inputs/lazy-and-or-null.csv \
// RUN:   2>&1 | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/lazy-and-or-unsettled.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}

// The right of an `and` and an `or` is computed only where the left leaves
// the answer open, so a product that overflows where the left settles it
// does not fail the run. A NULL on the left settles neither, and the product
// is computed there.

// CHECK: ----
// CHECK: both:
// CHECK: true
// CHECK: false
// CHECK: false
// CHECK: either:
// CHECK: true
// CHECK: true
// CHECK: false

// OVERFLOW: error: an arithmetic came to more than its result holds

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic_decimal.yaml"
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @boolean
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.function @multiply in @arithmetic "multiply:dec_dec"
  meld.function @gt in @comparison "gt:i32_i32"
  meld.function @lte in @comparison "lte:i32_i32"
  meld.function @gt_dec in @comparison "gt:dec_dec"
  meld.function @and in @boolean "and:bool"
  meld.function @or in @boolean "or:bool"

  meld.root names ["both", "either"] {
    %t = meld.named_table ["t"] columns ["x", "d"]
        : !meld.relation<!meld.nullable<i32>, !meld.decimal<38, 4>>

    %projected = meld.project %t {
    ^bb0(%x: !meld.nullable<i32>, %d: !meld.decimal<38, 4>):
      %zero = meld.literal 0 : i32
      %hundred = meld.literal #meld.decimal<5, "100.00">
      %none = meld.literal #meld.decimal<1, "0">
      %scaled = meld.call @multiply(%hundred, %d)
          : (!meld.decimal<5, 2>, !meld.decimal<38, 4>) -> !meld.decimal<38, 6>
      %positive = meld.call @gt_dec(%scaled, %none)
          : (!meld.decimal<38, 6>, !meld.decimal<1, 0>) -> i1
      %above = meld.call @gt(%x, %zero)
          : (!meld.nullable<i32>, i32) -> !meld.nullable<i1>
      %below = meld.call @lte(%x, %zero)
          : (!meld.nullable<i32>, i32) -> !meld.nullable<i1>
      %both = meld.call @and(%above, %positive)
          : (!meld.nullable<i1>, i1) -> !meld.nullable<i1>
      %either = meld.call @or(%below, %positive)
          : (!meld.nullable<i1>, i1) -> !meld.nullable<i1>
      meld.yield %both, %either : !meld.nullable<i1>, !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i1>, !meld.nullable<i1>>

    meld.yield %projected : !meld.relation<!meld.nullable<i1>, !meld.nullable<i1>>
  }
}
