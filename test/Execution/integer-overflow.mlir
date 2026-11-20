// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/integer-overflow-fits.csv | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/integer-overflow-fits.csv --chunk-rows 1 --jobs 3 \
// RUN:   | FileCheck %s
// RUN: not meld-run %s --table t=%S/Inputs/integer-overflow-sum.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/integer-overflow-difference.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/integer-overflow-product.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/integer-overflow-wide-product.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: %if cuda %{ meld-run %s --target gpu --table t=%S/Inputs/integer-overflow-fits.csv \
// RUN:   | FileCheck %s %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/integer-overflow-sum.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/integer-overflow-difference.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/integer-overflow-product.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/integer-overflow-wide-product.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}

// Integer arithmetic is checked as DuckDB checks it: results up to the
// limits of their type come out exact, a NULL row stays NULL whatever its
// other operand, and one past a limit fails the run.

// CHECK: ----
// CHECK: total:
// CHECK: 2147483647
// CHECK: null
// CHECK: -2147483646
// CHECK: difference:
// CHECK: 2147483645
// CHECK: null
// CHECK: -2147483648
// CHECK: product:
// CHECK: 2147483646
// CHECK: null
// CHECK: -2147483647
// CHECK: wide:
// CHECK: 9223372032559808512
// CHECK: -21
// CHECK: -9223372036854775807

// OVERFLOW: error: an arithmetic came to more than its result holds

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.function @add in @arithmetic "add:i32_i32"
  meld.function @subtract in @arithmetic "subtract:i32_i32"
  meld.function @multiply in @arithmetic "multiply:i32_i32"
  meld.function @multiply_wide in @arithmetic "multiply:i64_i64"

  meld.root names ["total", "difference", "product", "wide"] {
    %t = meld.named_table ["t"] columns ["a", "b", "c", "d"]
        : !meld.relation<!meld.nullable<i32>, i32, i64, i64>

    %projected = meld.project %t {
    ^bb0(%a: !meld.nullable<i32>, %b: i32, %c: i64, %d: i64):
      %total = meld.call @add(%a, %b) : (!meld.nullable<i32>, i32) -> !meld.nullable<i32>
      %difference = meld.call @subtract(%a, %b)
          : (!meld.nullable<i32>, i32) -> !meld.nullable<i32>
      %product = meld.call @multiply(%a, %b) : (!meld.nullable<i32>, i32) -> !meld.nullable<i32>
      %wide = meld.call @multiply_wide(%c, %d) : (i64, i64) -> i64
      meld.yield %total, %difference, %product, %wide
          : !meld.nullable<i32>, !meld.nullable<i32>, !meld.nullable<i32>, i64
    } : !meld.relation<!meld.nullable<i32>, !meld.nullable<i32>, !meld.nullable<i32>, i64>

    meld.yield %projected
        : !meld.relation<!meld.nullable<i32>, !meld.nullable<i32>, !meld.nullable<i32>, i64>
  }
}
