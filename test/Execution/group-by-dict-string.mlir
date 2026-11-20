// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// Grouping by a dictionary-encoded column, whose ten codes are
// 0 0 1 0 1 1 0 1 0 1.
//
// Equality of codes is equality of strings, which is what a dictionary is
// for, so grouping itself needs no dictionary: a code is a group key like
// any other. The dictionary is needed at the end, where the two keys that
// came out are answered with as the strings they stand for.

// CHECK: flag: string not null
// CHECK: quantity: double
// CHECK: lines: int64 not null

// CHECK:      flag:
// CHECK:      "A",
// CHECK-NEXT: "N"

// Code 0 takes 10, 20, 7, 1 and 4; code 1 takes 5, NULL, 3, 2 and 6.
// CHECK:      quantity:
// CHECK:      42,
// CHECK-NEXT: 16

// Five rows each, of which code 1 has one with no quantity to count.
// CHECK:      lines:
// CHECK:      5,
// CHECK-NEXT: 4

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["flag", "quantity", "lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_quantity"]
        : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %quantity: !meld.nullable<f64>):
      meld.yield %flag : !meld.dict_string<"returnflag">
    } measures {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %quantity: !meld.nullable<f64>):
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %lines = meld.measure all @count(%quantity)
          : (!meld.nullable<f64>) -> i64
      meld.yield %total, %lines : !meld.nullable<f64>, i64
    } : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>, i64>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %quantity: !meld.nullable<f64>, %lines: i64):
      meld.yield %flag : !meld.dict_string<"returnflag">
    } directions [asc_nulls_last]

    meld.yield %ordered
        : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>, i64>
  }
}
