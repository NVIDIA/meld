// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// `group-by.mlir`'s plan with ORDER BY revenue LIMIT 3: the three least
// valuable of its four groups, cheapest first.
//
//   flag status  revenue
//      0      0      305
//      1      0      100
//      0      1      110
//      1      1       70
//
// so the answer is the groups of 70, 100 and 110, in that order, and the
// group of 305 is the one the limit leaves out.
//
// The key is a measure rather than a column of the table: a sort orders the
// rows it is given, and the rows an aggregate gives are groups. Two
// pipeline breakers stack here, and the grouping runs first because the
// sort is above it — ordering groups is not ordering the rows they came
// from, and a limit on groups is not a limit on rows.

// CHECK: flag: int8 not null
// CHECK: status: int8 not null
// CHECK: revenue: double

// CHECK:      flag:
// CHECK:      1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 0

// CHECK:      status:
// CHECK:      1,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1

// CHECK:      revenue:
// CHECK:      70,
// CHECK-NEXT: 100,
// CHECK-NEXT: 110
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["flag", "status", "revenue"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus", "l_extendedprice"]
        : !meld.relation<i8, i8, f64>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %status: i8, %price: f64):
      meld.yield %flag, %status : i8, i8
    } measures {
    ^bb0(%flag: i8, %status: i8, %price: f64):
      %revenue = meld.measure all @sum(%price) : (f64) -> !meld.nullable<f64>
      meld.yield %revenue : !meld.nullable<f64>
    } : !meld.relation<i8, i8, !meld.nullable<f64>>

    %cheapest = meld.sort %grouped {
    ^bb0(%flag: i8, %status: i8, %revenue: !meld.nullable<f64>):
      meld.yield %revenue : !meld.nullable<f64>
    } directions [asc_nulls_last]

    %three = meld.fetch %cheapest offset 0 count 3
        : !meld.relation<i8, i8, !meld.nullable<f64>>

    meld.yield %three : !meld.relation<i8, i8, !meld.nullable<f64>>
  }
}
