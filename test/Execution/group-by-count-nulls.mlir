// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// A count answering in a type that admits NULL, over a group that has no
// value to count. A count of no values is zero and not NULL, and a count
// is the one measure that is so: a sum, a least and a greatest of no
// values have no answer, and say so.
//
//   flag status  quantity
//      0      0  10 -4 20
//      0      1  7 7
//      1      0  NULL NULL
//      1      1  -9 -3
//
// The third group is the one being tested. A grouped measure keeps whether
// its group has seen a value in the column's validity bit, and a count has
// nothing to keep there, so what it has to write is that it has an answer
// at every row — including the rows it does not count, which for this
// group is all of them.

// CHECK: quantity: double
// CHECK: lines: int64

// CHECK:      quantity:
// CHECK:      26,
// CHECK-NEXT: 14,
// CHECK-NEXT: null,
// CHECK-NEXT: -12

// CHECK:      lines:
// CHECK:      3,
// CHECK-NEXT: 2,
// CHECK-NEXT: 0,
// CHECK-NEXT: 2
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["flag", "status", "quantity", "lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus", "l_quantity"]
        : !meld.relation<i8, i8, !meld.nullable<f64>>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>):
      meld.yield %flag, %status : i8, i8
    } measures {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>):
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %lines = meld.measure all @count(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<i64>
      meld.yield %total, %lines
          : !meld.nullable<f64>, !meld.nullable<i64>
    } : !meld.relation<i8, i8, !meld.nullable<f64>, !meld.nullable<i64>>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: i8, %status: i8, %measure1: !meld.nullable<f64>, %measure2: !meld.nullable<i64>):
      meld.yield %flag, %status : i8, i8
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered
        : !meld.relation<i8, i8, !meld.nullable<f64>, !meld.nullable<i64>>
  }
}
