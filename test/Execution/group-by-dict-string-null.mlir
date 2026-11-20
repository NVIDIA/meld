// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-null-flag.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict | FileCheck %s

// A code says which string, and NULL says there is none: a row with no
// code stands for no string, and the group of them is answered with as
// NULL rather than as a string the dictionary was asked for.
//
// The six flags are 0, none, 1, none, 0, 1, so the groups take quantities
// 10 and 2, then 5 and 3, then 7 and 4.

// CHECK: flag: string

// CHECK:      flag:
// CHECK:      "A",
// CHECK-NEXT: "N",
// CHECK-NEXT: null

// CHECK:      quantity:
// CHECK:      12,
// CHECK-NEXT: 11,
// CHECK-NEXT: 8

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["flag", "quantity"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_quantity"]
        : !meld.relation<!meld.nullable<!meld.dict_string<"returnflag">>, f64>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: !meld.nullable<!meld.dict_string<"returnflag">>, %quantity: f64):
      meld.yield %flag : !meld.nullable<!meld.dict_string<"returnflag">>
    } measures {
    ^bb0(%flag: !meld.nullable<!meld.dict_string<"returnflag">>, %quantity: f64):
      %total = meld.measure all @sum(%quantity) : (f64) -> !meld.nullable<f64>
      meld.yield %total : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<!meld.dict_string<"returnflag">>, !meld.nullable<f64>>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: !meld.nullable<!meld.dict_string<"returnflag">>, %quantity: !meld.nullable<f64>):
      meld.yield %quantity : !meld.nullable<f64>
    } directions [desc_nulls_last]

    meld.yield %ordered
        : !meld.relation<!meld.nullable<!meld.dict_string<"returnflag">>, !meld.nullable<f64>>
  }
}
