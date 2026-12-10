// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-string-flags.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-string-flags.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-string-flags.csv \
// RUN:   --chunk-rows 3 --jobs 4 --wide-string-offsets | FileCheck %s

// Q1's grouping by two strings. NULL is a group of its own, and two flags
// differing only in their last byte past the first eight are two groups.
// The strings' offsets may be 64-bit as well as 32-bit.

// CHECK:      flag:
// CHECK:      "A",
// CHECK-NEXT: "N",
// CHECK-NEXT: "N",
// CHECK-NEXT: "R",
// CHECK-NEXT: "longer than eight",
// CHECK-NEXT: "longer than eighu",
// CHECK-NEXT: null

// CHECK:      status:
// CHECK:      "F",
// CHECK-NEXT: "F",
// CHECK-NEXT: "O",
// CHECK-NEXT: "F",
// CHECK-NEXT: "F",
// CHECK-NEXT: "F",
// CHECK-NEXT: "O"

// CHECK:      quantity:
// CHECK:      17,
// CHECK-NEXT: 64,
// CHECK-NEXT: 266,
// CHECK-NEXT: 132,
// CHECK-NEXT: 3072,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 544

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:i64"

  meld.root names ["flag", "status", "quantity"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus", "l_quantity"]
        : !meld.relation<!meld.nullable<!meld.varchar>, !meld.varchar, i64>

    %groups = meld.aggregate %lineitem keys {
    ^bb0(%flag: !meld.nullable<!meld.varchar>, %status: !meld.varchar, %quantity: i64):
      meld.yield %flag, %status : !meld.nullable<!meld.varchar>, !meld.varchar
    } measures {
    ^bb0(%flag: !meld.nullable<!meld.varchar>, %status: !meld.varchar, %quantity: i64):
      %total = meld.measure all @sum(%quantity) : (i64) -> !meld.nullable<i64>
      meld.yield %total : !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<!meld.varchar>, !meld.varchar, !meld.nullable<i64>>

    %ordered = meld.sort %groups {
    ^bb0(%flag: !meld.nullable<!meld.varchar>, %status: !meld.varchar,
         %total: !meld.nullable<i64>):
      meld.yield %flag, %status : !meld.nullable<!meld.varchar>, !meld.varchar
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered
        : !meld.relation<!meld.nullable<!meld.varchar>, !meld.varchar, !meld.nullable<i64>>
  }
}
