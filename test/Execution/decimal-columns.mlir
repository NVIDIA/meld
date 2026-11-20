// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Decimal columns read and written as their unscaled values: a price of
// 17954.55 at scale 2 goes through the unit as 1795455 and comes out as the
// same digits. A quantity of 9 digits is held in 32 bits, and the literal
// is wider than 18, so it is held in 128, the width a SUM of decimals
// answers in.

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// CHECK: price: decimal64(15, 2)
// CHECK: discount: decimal64(15, 2)
// CHECK: wide: decimal128(38, 2)
// CHECK: quantity: decimal32(9, 1)
// CHECK: 17954.55
// CHECK: 45983.16
// CHECK: 25284.00
// CHECK: 6829.05
// CHECK: 2618.42
// CHECK: 0.06
// CHECK: 0.09
// CHECK: null
// CHECK: 0.05
// CHECK: -123456789012345678901234567890.12
// CHECK: 17.0
// CHECK: 36.0
// CHECK: null

meld.plan version "0.99.0" {
  meld.root names ["price", "discount", "wide", "quantity"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_extendedprice", "l_discount", "l_quantity"]
        : !meld.relation<!meld.decimal<15, 2>,
                         !meld.nullable<!meld.decimal<15, 2>>,
                         !meld.nullable<!meld.decimal<9, 1>>>

    %projected = meld.project %lineitem {
    ^bb0(%price: !meld.decimal<15, 2>,
         %discount: !meld.nullable<!meld.decimal<15, 2>>,
         %quantity: !meld.nullable<!meld.decimal<9, 1>>):
      %wide = meld.literal
          #meld.decimal<38, "-123456789012345678901234567890.12">
      meld.yield %price, %discount, %wide, %quantity
          : !meld.decimal<15, 2>, !meld.nullable<!meld.decimal<15, 2>>,
            !meld.decimal<38, 2>, !meld.nullable<!meld.decimal<9, 1>>
    } : !meld.relation<!meld.decimal<15, 2>,
                       !meld.nullable<!meld.decimal<15, 2>>,
                       !meld.decimal<38, 2>, !meld.nullable<!meld.decimal<9, 1>>>

    meld.yield %projected
        : !meld.relation<!meld.decimal<15, 2>,
                         !meld.nullable<!meld.decimal<15, 2>>,
                         !meld.decimal<38, 2>, !meld.nullable<!meld.decimal<9, 1>>>
  }
}
