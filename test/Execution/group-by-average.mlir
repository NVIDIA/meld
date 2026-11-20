// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// An average per group, which is where keeping the sum and the count
// rather than the average earns its keep twice over: the groups one call
// of the unit met are folded with the groups another met, and a group the
// two of them both met is folded from both. An average folds from neither.
//
// The group table holds three columns for the two measures the plan
// names: the key, the average's sum, the average's count, and the count
// the plan asked for. Only the key and the last of those are columns the
// plan would recognise; the division turns the middle two into the one it
// asked for, after the last call is in.
//
// The same ten rows as `group-by.mlir`, grouped the same way, by flag and
// status.
//
//   flag status  quantity
//      0      0  10 20 1
//      1      0  5 NULL 2
//      0      1  7 4
//      1      1  3 6

// CHECK: flag: int8 not null
// CHECK: status: int8 not null
// CHECK: mean: double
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

// 31/3, 11/2, 7/2 and 9/2. The group of flag 1 and status 0 is the one
// worth watching: it has three rows and one of them is NULL, so its
// average is 7/2 and not 7/3 — the count under an average counts the
// values it added, not the rows it was offered, which is exactly what the
// `lines` beside it also says.
// CHECK:      mean:
// CHECK:      10.333333333333334,
// CHECK-NEXT: 5.5,
// CHECK-NEXT: 3.5,
// CHECK-NEXT: 4.5

// CHECK:      lines:
// CHECK:      3,
// CHECK-NEXT: 2,
// CHECK-NEXT: 2,
// CHECK-NEXT: 2

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg in @arithmetic "avg:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["flag", "status", "mean", "lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus", "l_quantity"]
        : !meld.relation<i8, i8, !meld.nullable<f64>>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>):
      meld.yield %flag, %status : i8, i8
    } measures {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>):
      %mean = meld.measure all @avg(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %lines = meld.measure all @count(%quantity)
          : (!meld.nullable<f64>) -> i64
      meld.yield %mean, %lines : !meld.nullable<f64>, i64
    } : !meld.relation<i8, i8, !meld.nullable<f64>, i64>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: i8, %status: i8, %measure1: !meld.nullable<f64>, %measure2: i64):
      meld.yield %flag, %status : i8, i8
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered : !meld.relation<i8, i8, !meld.nullable<f64>, i64>
  }
}
