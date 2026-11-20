// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// Grouped sums of 128-bit decimals on the GPU, where every lane adds into
// the group's total at once: a word at a time, the low word's carry going
// into the high word. Each price is multiplied by -10^19 so that every
// value has a high word of its own and adding the low words carries out.
//
// RUN: meld-run %s --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv | FileCheck %s
// RUN: meld-run %s --target gpu --gpu-block-size 1 --gpu-grid-size 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv | FileCheck %s
// RUN: meld-run %s --target gpu --group-table-slots 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv | FileCheck %s
//
// And the CPU, which answers the same.
//
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// CHECK:      revenue:
// CHECK:      305.00,
// CHECK-NEXT: 110.00,
// CHECK-NEXT: 100.00,
// CHECK-NEXT: 70.00
// CHECK:      scaled:
// CHECK:      -3050000000000000000000.00,
// CHECK-NEXT: -1100000000000000000000.00,
// CHECK-NEXT: -1000000000000000000000.00,
// CHECK-NEXT: -700000000000000000000.00

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic_decimal.yaml"
  meld.function @sum in @arithmetic "sum:dec"
  meld.function @multiply in @arithmetic "multiply:dec_dec"

  meld.root names ["flag", "status", "revenue", "scaled"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus", "l_extendedprice"]
        : !meld.relation<i8, i8, !meld.decimal<15, 2>>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %status: i8, %price: !meld.decimal<15, 2>):
      meld.yield %flag, %status : i8, i8
    } measures {
    ^bb0(%flag: i8, %status: i8, %price: !meld.decimal<15, 2>):
      %revenue = meld.measure all @sum(%price)
          : (!meld.decimal<15, 2>) -> !meld.nullable<!meld.decimal<38, 2>>
      %factor = meld.literal #meld.decimal<20, "-10000000000000000000">
      %scaled_price = meld.call @multiply(%price, %factor)
          : (!meld.decimal<15, 2>, !meld.decimal<20, 0>) -> !meld.decimal<35, 2>
      %scaled = meld.measure all @sum(%scaled_price)
          : (!meld.decimal<35, 2>) -> !meld.nullable<!meld.decimal<38, 2>>
      meld.yield %revenue, %scaled
          : !meld.nullable<!meld.decimal<38, 2>>, !meld.nullable<!meld.decimal<38, 2>>
    } : !meld.relation<i8, i8, !meld.nullable<!meld.decimal<38, 2>>,
                       !meld.nullable<!meld.decimal<38, 2>>>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: i8, %status: i8, %revenue: !meld.nullable<!meld.decimal<38, 2>>,
         %scaled: !meld.nullable<!meld.decimal<38, 2>>):
      meld.yield %flag, %status : i8, i8
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered
        : !meld.relation<i8, i8, !meld.nullable<!meld.decimal<38, 2>>,
                         !meld.nullable<!meld.decimal<38, 2>>>
  }
}
