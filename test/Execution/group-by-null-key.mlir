// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-null-flag.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-null-flag.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// NULL is a group like any other: the rows whose flag is missing are all
// in one group together, and in none with a row whose flag is there.
//
//   flag  quantity
//      0  10 2
//   NULL  5 3
//      1  7 4

// CHECK: flag: int8
// CHECK: quantity: double
// CHECK: lines: int64 not null

// CHECK:      flag:
// CHECK:      0,
// CHECK-NEXT: 1,
// CHECK-NEXT: null
// CHECK-NEXT: ]

// CHECK:      quantity:
// CHECK:      12,
// CHECK-NEXT: 11,
// CHECK-NEXT: 8

// CHECK:      lines:
// CHECK:      2,
// CHECK-NEXT: 2,
// CHECK-NEXT: 2
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["flag", "quantity", "lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_quantity"]
        : !meld.relation<!meld.nullable<i8>, f64>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: !meld.nullable<i8>, %quantity: f64):
      meld.yield %flag : !meld.nullable<i8>
    } measures {
    ^bb0(%flag: !meld.nullable<i8>, %quantity: f64):
      %total = meld.measure all @sum(%quantity) : (f64) -> !meld.nullable<f64>
      %lines = meld.measure all @count(%quantity) : (f64) -> i64
      meld.yield %total, %lines : !meld.nullable<f64>, i64
    } : !meld.relation<!meld.nullable<i8>, !meld.nullable<f64>, i64>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: !meld.nullable<i8>, %quantity: !meld.nullable<f64>, %lines: i64):
      meld.yield %flag : !meld.nullable<i8>
    } directions [asc_nulls_last]

    meld.yield %ordered
        : !meld.relation<!meld.nullable<i8>, !meld.nullable<f64>, i64>
  }
}
