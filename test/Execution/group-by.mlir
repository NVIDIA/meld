// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --group-table-slots 1 | FileCheck %s

// TPC-H Q1's shape over ten rows: group the lines by their flag and their
// status, and total what falls in each group.
//
//   flag status  quantity   price
//      0      0  10 20 1    100 200 5
//      1      0  5 NULL 2   50 30 20
//      0      1  7 4        70 40
//      1      1  3 6        10 60
//
// Which group a row's totals are under is the whole of what is being
// tested here, so the columns are read across: the first row of the
// answer is flag 0, status 0 and the totals of that group.
//
// The runs expect the same rows in the same order, down to a chunk of one
// row, which each group is then spread over several of. Splitting the
// input decides nothing about the answer.
//
// Neither does the room the groups were first given. The last run starts
// the table at a single slot, which the second group of the ten rows
// outgrows: what that launch wrote is thrown away and it runs again over
// twice the slots, and again, until the groups fit. How many slots a table
// is given is a guess, so getting it wrong has to cost passes and nothing
// else.

// CHECK: flag: int8 not null
// CHECK: status: int8 not null
// CHECK: quantity: double
// CHECK: revenue: double
// CHECK: lines: int64 not null

// CHECK:      flag:
// CHECK:      0,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1

// CHECK:      status:
// CHECK:      0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1

// A NULL quantity is in no total, though the row it is in is in its group
// like any other: the group of flag 1 and status 0 adds 5 and 2 and
// counts two lines, over three rows.
// CHECK:      quantity:
// CHECK:      31,
// CHECK-NEXT: 11,
// CHECK-NEXT: 7,
// CHECK-NEXT: 9

// CHECK:      revenue:
// CHECK:      305,
// CHECK-NEXT: 110,
// CHECK-NEXT: 100,
// CHECK-NEXT: 70

// Four groups and no more: a row joins a group rather than making one.
// CHECK:      lines:
// CHECK:      3,
// CHECK-NEXT: 2,
// CHECK-NEXT: 2,
// CHECK-NEXT: 2
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["flag", "status", "quantity", "revenue", "lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus", "l_quantity", "l_extendedprice"]
        : !meld.relation<i8, i8, !meld.nullable<f64>, f64>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>, %price: f64):
      meld.yield %flag, %status : i8, i8
    } measures {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>, %price: f64):
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %revenue = meld.measure all @sum(%price) : (f64) -> !meld.nullable<f64>
      %lines = meld.measure all @count(%quantity)
          : (!meld.nullable<f64>) -> i64
      meld.yield %total, %revenue, %lines
          : !meld.nullable<f64>, !meld.nullable<f64>, i64
    } : !meld.relation<i8, i8, !meld.nullable<f64>, !meld.nullable<f64>, i64>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: i8, %status: i8, %measure1: !meld.nullable<f64>, %measure2: !meld.nullable<f64>,
         %measure3: i64):
      meld.yield %flag, %status : i8, i8
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered
        : !meld.relation<i8, i8, !meld.nullable<f64>, !meld.nullable<f64>, i64>
  }
}
