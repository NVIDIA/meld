// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --group-table-slots 1 | FileCheck %s

// Q1's sums of decimals, by group: each group's total is kept in 128 bits
// in the group table, and the calls' tables are folded together in them.
// The NULL quantity of group (1, 0) is no value. The greatest square is a
// value of 128 bits too, and a new group's starts at the least of them,
// which takes both words of the identity a group is started at.

// CHECK:      quantity: decimal128(38, 2)
// CHECK:      revenue: decimal128(38, 2)
// CHECK:      square: decimal128(30, 4)
// CHECK:      quantity:
// CHECK:      31.00,
// CHECK-NEXT: 11.00,
// CHECK-NEXT: 7.00,
// CHECK-NEXT: 9.00
// CHECK:      revenue:
// CHECK:      305.00,
// CHECK-NEXT: 110.00,
// CHECK-NEXT: 100.00,
// CHECK-NEXT: 70.00
// CHECK:      square:
// CHECK:      40000.0000,
// CHECK-NEXT: 4900.0000,
// CHECK-NEXT: 2500.0000,
// CHECK-NEXT: 3600.0000

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic_decimal.yaml"
  meld.function @sum in @arithmetic "sum:dec"
  meld.function @max in @arithmetic "max:dec"
  meld.function @multiply in @arithmetic "multiply:dec_dec"

  meld.root names ["flag", "status", "quantity", "revenue", "square"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus", "l_quantity", "l_extendedprice"]
        : !meld.relation<i8, i8, !meld.nullable<!meld.decimal<15, 2>>, !meld.decimal<15, 2>>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<!meld.decimal<15, 2>>,
         %price: !meld.decimal<15, 2>):
      meld.yield %flag, %status : i8, i8
    } measures {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<!meld.decimal<15, 2>>,
         %price: !meld.decimal<15, 2>):
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<!meld.decimal<15, 2>>) -> !meld.nullable<!meld.decimal<38, 2>>
      %revenue = meld.measure all @sum(%price)
          : (!meld.decimal<15, 2>) -> !meld.nullable<!meld.decimal<38, 2>>
      %squared = meld.call @multiply(%price, %price)
          : (!meld.decimal<15, 2>, !meld.decimal<15, 2>) -> !meld.decimal<30, 4>
      %square = meld.measure all @max(%squared)
          : (!meld.decimal<30, 4>) -> !meld.nullable<!meld.decimal<30, 4>>
      meld.yield %total, %revenue, %square
          : !meld.nullable<!meld.decimal<38, 2>>, !meld.nullable<!meld.decimal<38, 2>>,
            !meld.nullable<!meld.decimal<30, 4>>
    } : !meld.relation<i8, i8, !meld.nullable<!meld.decimal<38, 2>>,
                       !meld.nullable<!meld.decimal<38, 2>>, !meld.nullable<!meld.decimal<30, 4>>>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: i8, %status: i8, %measure1: !meld.nullable<!meld.decimal<38, 2>>,
         %measure2: !meld.nullable<!meld.decimal<38, 2>>,
         %measure3: !meld.nullable<!meld.decimal<30, 4>>):
      meld.yield %flag, %status : i8, i8
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered
        : !meld.relation<i8, i8, !meld.nullable<!meld.decimal<38, 2>>,
                         !meld.nullable<!meld.decimal<38, 2>>, !meld.nullable<!meld.decimal<30, 4>>>
  }
}
