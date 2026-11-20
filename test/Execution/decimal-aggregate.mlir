// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s
// RUN: %if cuda %{ meld-run %s --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s %}

// SUM, MIN and MAX of decimals over the whole table. A sum answers in 38
// digits and so adds up in 128 bits, and every call's partial sum is
// folded into the others' in those bits too. The NULL discount is no
// value, so it moves none of them.

// CHECK: revenue: decimal128(38, 2)
// CHECK: discounts: decimal128(38, 2)
// CHECK: least: decimal64(15, 2)
// CHECK: greatest: decimal64(15, 2)
// CHECK: 235913.08
// CHECK: 0.55
// CHECK: 0.04
// CHECK: 0.09

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic_decimal.yaml"
  meld.function @sum in @arithmetic "sum:dec"
  meld.function @min in @arithmetic "min:dec"
  meld.function @max in @arithmetic "max:dec"

  meld.root names ["revenue", "discounts", "least", "greatest"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_extendedprice", "l_discount"]
        : !meld.relation<!meld.decimal<15, 2>, !meld.nullable<!meld.decimal<15, 2>>>

    %totals = meld.aggregate %lineitem keys {
    ^bb0(%price: !meld.decimal<15, 2>, %discount: !meld.nullable<!meld.decimal<15, 2>>):
      meld.yield
    } measures {
    ^bb0(%price: !meld.decimal<15, 2>, %discount: !meld.nullable<!meld.decimal<15, 2>>):
      %revenue = meld.measure all @sum(%price)
          : (!meld.decimal<15, 2>) -> !meld.nullable<!meld.decimal<38, 2>>
      %discounts = meld.measure all @sum(%discount)
          : (!meld.nullable<!meld.decimal<15, 2>>) -> !meld.nullable<!meld.decimal<38, 2>>
      %least = meld.measure all @min(%discount)
          : (!meld.nullable<!meld.decimal<15, 2>>) -> !meld.nullable<!meld.decimal<15, 2>>
      %greatest = meld.measure all @max(%discount)
          : (!meld.nullable<!meld.decimal<15, 2>>) -> !meld.nullable<!meld.decimal<15, 2>>
      meld.yield %revenue, %discounts, %least, %greatest
          : !meld.nullable<!meld.decimal<38, 2>>, !meld.nullable<!meld.decimal<38, 2>>,
            !meld.nullable<!meld.decimal<15, 2>>, !meld.nullable<!meld.decimal<15, 2>>
    } : !meld.relation<!meld.nullable<!meld.decimal<38, 2>>, !meld.nullable<!meld.decimal<38, 2>>,
                       !meld.nullable<!meld.decimal<15, 2>>, !meld.nullable<!meld.decimal<15, 2>>>

    meld.yield %totals
        : !meld.relation<!meld.nullable<!meld.decimal<38, 2>>,
                         !meld.nullable<!meld.decimal<38, 2>>,
                         !meld.nullable<!meld.decimal<15, 2>>, !meld.nullable<!meld.decimal<15, 2>>>
  }
}
