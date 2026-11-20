// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: %if cuda %{ meld-run %s --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv | FileCheck %s %}

// Q1's averages of decimals, which DuckDB answers as doubles. Each is the
// exact sum of its group's values, in 128 bits, divided by their count, so
// only the division rounds. The NULL quantity of group (1, 0) is neither
// added nor counted.

// CHECK:      quantity: double
// CHECK:      price: double
// CHECK:      quantity:
// CHECK:      10.333333333333334,
// CHECK-NEXT: 5.5,
// CHECK-NEXT: 3.5,
// CHECK-NEXT: 4.5
// CHECK:      price:
// CHECK:      101.66666666666667,
// CHECK-NEXT: 55,
// CHECK-NEXT: 33.333333333333336,
// CHECK-NEXT: 35

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic_decimal.yaml"
  meld.function @avg in @arithmetic "avg:dec"

  meld.root names ["flag", "status", "quantity", "price"] {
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
      %average_quantity = meld.measure all @avg(%quantity)
          : (!meld.nullable<!meld.decimal<15, 2>>) -> !meld.nullable<f64>
      %average_price = meld.measure all @avg(%price)
          : (!meld.decimal<15, 2>) -> !meld.nullable<f64>
      meld.yield %average_quantity, %average_price : !meld.nullable<f64>, !meld.nullable<f64>
    } : !meld.relation<i8, i8, !meld.nullable<f64>, !meld.nullable<f64>>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: i8, %status: i8, %measure1: !meld.nullable<f64>, %measure2: !meld.nullable<f64>):
      meld.yield %flag, %status : i8, i8
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered : !meld.relation<i8, i8, !meld.nullable<f64>, !meld.nullable<f64>>
  }
}
