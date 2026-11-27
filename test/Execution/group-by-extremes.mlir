// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// The least and the greatest of each group, which is where a group's
// starting value can be seen: a group starts at the far end of the type
// so that the first value it meets beats it, and a group that meets no
// value at all has to answer NULL rather than that far end.
//
//   flag status  quantity        partkey
//      0      0  10 -4 20        7 3 11
//      0      1  7 7             2 2
//      1      0  NULL NULL       5 9
//      1      1  -9 -3           -6 -2
//
// Two of these would pass with a group starting at zero and are here
// because they would not pass with anything else: the group of flag 1 and
// status 1, every value of which is below zero, and the group of flag 1
// and status 0, which has no quantity at all.

// CHECK: cheapest: double
// CHECK: dearest: double
// CHECK: smallest_part: int32
// CHECK: largest_part: int32

// CHECK:      cheapest:
// CHECK:      -4,
// CHECK-NEXT: 7,
// CHECK-NEXT: null,
// CHECK-NEXT: -9

// CHECK:      dearest:
// CHECK:      20,
// CHECK-NEXT: 7,
// CHECK-NEXT: null,
// CHECK-NEXT: -3

// A part number is there on every row, so these answer for every group,
// including the one whose quantities are all missing.
// CHECK:      smallest_part:
// CHECK:      3,
// CHECK-NEXT: 2,
// CHECK-NEXT: 5,
// CHECK-NEXT: -6

// CHECK:      largest_part:
// CHECK:      11,
// CHECK-NEXT: 2,
// CHECK-NEXT: 9,
// CHECK-NEXT: -2

// A NaN is not a missing value: it orders above every number, so a NaN
// anywhere in a group is the group's greatest, and its least only where
// every value is one. The same input again with one of the first group's
// quantities a NaN, which changes only that group's greatest, and with a
// last group whose one quantity is a NaN, which a least starting at an
// infinity would answer with the infinity.
//
// How the rows fall into chunks must not change the answer, and this is
// the case that would let it: the fold a call of the unit does and the fold
// that combines what the calls left are written twice, in two languages,
// and only a NaN tells them apart.
//
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-nan.csv \
// RUN:   | FileCheck %s --check-prefix=NAN
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-nan.csv \
// RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s --check-prefix=NAN
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-nan.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s --check-prefix=NAN

// NAN:      cheapest:
// NAN:      -4,
// NAN-NEXT: 7,
// NAN-NEXT: null,
// NAN-NEXT: -9,
// NAN-NEXT: nan

// NAN:      dearest:
// NAN:      nan,
// NAN-NEXT: 7,
// NAN-NEXT: null,
// NAN-NEXT: -3,
// NAN-NEXT: nan

// The part numbers are untouched, so a NaN stayed in the measure it
// arrived in rather than spreading across the group's row.
// NAN:      smallest_part:
// NAN:      3,
// NAN-NEXT: 2,
// NAN-NEXT: 5,
// NAN-NEXT: -6,
// NAN-NEXT: 4

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @min_price in @arithmetic "min:fp64"
  meld.function @max_price in @arithmetic "max:fp64"
  meld.function @min_part in @arithmetic "min:i32"
  meld.function @max_part in @arithmetic "max:i32"

  meld.root names ["flag", "status", "cheapest", "dearest",
                   "smallest_part", "largest_part"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus", "l_quantity", "l_partkey"]
        : !meld.relation<i8, i8, !meld.nullable<f64>, i32>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>, %part: i32):
      meld.yield %flag, %status : i8, i8
    } measures {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>, %part: i32):
      %cheapest = meld.measure all @min_price(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %dearest = meld.measure all @max_price(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %smallest = meld.measure all @min_part(%part) : (i32) -> !meld.nullable<i32>
      %largest = meld.measure all @max_part(%part) : (i32) -> !meld.nullable<i32>
      meld.yield %cheapest, %dearest, %smallest, %largest
          : !meld.nullable<f64>, !meld.nullable<f64>, !meld.nullable<i32>,
            !meld.nullable<i32>
    } : !meld.relation<i8, i8, !meld.nullable<f64>, !meld.nullable<f64>,
                       !meld.nullable<i32>, !meld.nullable<i32>>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: i8, %status: i8, %measure1: !meld.nullable<f64>, %measure2: !meld.nullable<f64>,
         %measure3: !meld.nullable<i32>, %measure4: !meld.nullable<i32>):
      meld.yield %flag, %status : i8, i8
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered
        : !meld.relation<i8, i8, !meld.nullable<f64>, !meld.nullable<f64>,
                         !meld.nullable<i32>, !meld.nullable<i32>>
  }
}
