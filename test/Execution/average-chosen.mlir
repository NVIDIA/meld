// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// The two things left until the answer, together: a projection choosing
// among an aggregation's columns, over an aggregation one of whose
// columns is an average.
//
// They are left until the same moment but they are not the same work, and
// this is where that shows. The columns the projection chooses are the
// plan's — the key and the average, which is what an aggregation of these
// measures produces — while the columns the unit wrote are the key, the
// average's sum, the average's count and the count the plan asked for.
// Neither numbering is the other, so the answer is read through both: the
// projection says which of the plan's columns, and the unit's layout says
// where each of those is to be found.
//
// This one drops a key, drops a measure, and asks for the average before
// the key it is grouped by. The same ten rows as `group-by.mlir`:
//
//   flag status  quantity
//      0      0  10 20 1
//      1      0  5 NULL 2
//      0      1  7 4
//      1      1  3 6

// CHECK: mean: double
// CHECK: flag: int8 not null

// CHECK:      mean:
// CHECK:      5.5,
// CHECK-NEXT: 10.333333333333334,
// CHECK-NEXT: 3.5,
// CHECK-NEXT: 4.5

// The status is dropped and still grouped by, so flag 0 answers twice,
// once for each status it was found with.
// CHECK:      flag:
// CHECK:      0,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg in @arithmetic "avg:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["mean", "flag"] {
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

    %chosen = meld.project %grouped {
    ^bb0(%flag: i8, %status: i8, %mean: !meld.nullable<f64>, %lines: i64):
      meld.yield %mean, %flag : !meld.nullable<f64>, i8
    } : !meld.relation<!meld.nullable<f64>, i8>

    %ordered = meld.sort %chosen {
    ^bb0(%mean: !meld.nullable<f64>, %flag: i8):
      meld.yield %flag, %mean : i8, !meld.nullable<f64>
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered : !meld.relation<!meld.nullable<f64>, i8>
  }
}
