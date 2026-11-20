// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// SQL names the grouped expressions and the aggregates of a SELECT in
// whatever order it likes, and names neither all of them nor each of them
// once. An aggregation cannot say that itself — its keys come first and
// its measures after, which is the order its table is built in — so what
// says it is a projection above it, choosing among the columns.
//
// This one does all three things a choice can do: it answers with a
// measure before a key, it drops a key, and it repeats one. The same ten
// rows as `group-by.mlir`, grouped the same way, by flag and status.
//
//   flag status  quantity
//      0      0  10 20 1
//      1      0  5 NULL 2
//      0      1  7 4
//      1      1  3 6
//
// Dropping the status is the part worth watching: the rows are still
// grouped by it, so flag 0 answers twice, once for each status it was
// found with. A key the answer does not show is still a key.

// CHECK: quantity: double
// CHECK: flag: int8 not null
// CHECK: lines: int64 not null
// CHECK: flag_again: int8 not null

// CHECK:      quantity:
// CHECK:      11,
// CHECK-NEXT: 31,
// CHECK-NEXT: 7,
// CHECK-NEXT: 9

// CHECK:      flag:
// CHECK:      0,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1

// A NULL quantity is in no total but is in its group, so the group of
// flag 1 and status 0 counts two lines over three rows.
// CHECK:      lines:
// CHECK:      2,
// CHECK-NEXT: 3,
// CHECK-NEXT: 2,
// CHECK-NEXT: 2

// The same column twice is the same values twice: a choice says where a
// column goes and never what is in one.
// CHECK:      flag_again:
// CHECK:      0,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["quantity", "flag", "lines", "flag_again"] {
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
          : (!meld.nullable<f64>) -> i64
      meld.yield %total, %lines : !meld.nullable<f64>, i64
    } : !meld.relation<i8, i8, !meld.nullable<f64>, i64>

    %chosen = meld.project %grouped {
    ^bb0(%flag: i8, %status: i8, %total: !meld.nullable<f64>, %lines: i64):
      meld.yield %total, %flag, %lines, %flag
          : !meld.nullable<f64>, i8, i64, i8
    } : !meld.relation<!meld.nullable<f64>, i8, i64, i8>

    %ordered = meld.sort %chosen {
    ^bb0(%total: !meld.nullable<f64>, %flag: i8, %lines: i64, %flag_again: i8):
      meld.yield %flag, %total : i8, !meld.nullable<f64>
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered : !meld.relation<!meld.nullable<f64>, i8, i64, i8>
  }
}
