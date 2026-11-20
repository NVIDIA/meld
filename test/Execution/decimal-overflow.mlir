// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/decimal-overflow-fits.csv | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/decimal-overflow-fits.csv --chunk-rows 1 --jobs 3 \
// RUN:   | FileCheck %s
// RUN: not meld-run %s --table t=%S/Inputs/decimal-overflow-product.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/decimal-overflow-rescale.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/decimal-overflow-sum.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: %if cuda %{ meld-run %s --target gpu --table t=%S/Inputs/decimal-overflow-fits.csv \
// RUN:   | FileCheck %s %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/decimal-overflow-product.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/decimal-overflow-rescale.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/decimal-overflow-sum.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}

// Results capped at 38 digits, as DuckDB caps them, short of the 43 and 41
// their operands can come to. Each is checked: the product, the operand an
// addition rescales, and the sum. Values that fit come out exact, a NULL
// row stays NULL, and one that does not fit fails the run.

// CHECK: ----
// CHECK: scaled:
// CHECK: 1234.560000
// CHECK: null
// CHECK: -999999999999999999999999999999.990000
// CHECK: total:
// CHECK: 3.50
// CHECK: -3.25
// CHECK: 123456789012345678901234567890123457.78
// CHECK: difference:
// CHECK: -0.50
// CHECK: 2.75
// CHECK: 123456789012345678901234567890123455.78

// OVERFLOW: error: an arithmetic came to more than its result holds

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic_decimal.yaml"
  meld.function @add in @arithmetic "add:dec_dec"
  meld.function @subtract in @arithmetic "subtract:dec_dec"
  meld.function @multiply in @arithmetic "multiply:dec_dec"

  meld.root names ["scaled", "total", "difference"] {
    %t = meld.named_table ["t"] columns ["a", "b", "c"]
        : !meld.relation<!meld.nullable<!meld.decimal<38, 4>>, !meld.decimal<38, 2>,
                         !meld.decimal<38, 0>>

    %projected = meld.project %t {
    ^bb0(%a: !meld.nullable<!meld.decimal<38, 4>>, %b: !meld.decimal<38, 2>,
         %c: !meld.decimal<38, 0>):
      %hundred = meld.literal #meld.decimal<5, "100.00">
      %scaled = meld.call @multiply(%hundred, %a)
          : (!meld.decimal<5, 2>, !meld.nullable<!meld.decimal<38, 4>>)
          -> !meld.nullable<!meld.decimal<38, 6>>
      %total = meld.call @add(%b, %c)
          : (!meld.decimal<38, 2>, !meld.decimal<38, 0>) -> !meld.decimal<38, 2>
      %difference = meld.call @subtract(%b, %c)
          : (!meld.decimal<38, 2>, !meld.decimal<38, 0>) -> !meld.decimal<38, 2>
      meld.yield %scaled, %total, %difference
          : !meld.nullable<!meld.decimal<38, 6>>, !meld.decimal<38, 2>, !meld.decimal<38, 2>
    } : !meld.relation<!meld.nullable<!meld.decimal<38, 6>>, !meld.decimal<38, 2>,
                       !meld.decimal<38, 2>>

    meld.yield %projected
        : !meld.relation<!meld.nullable<!meld.decimal<38, 6>>, !meld.decimal<38, 2>,
                         !meld.decimal<38, 2>>
  }
}
