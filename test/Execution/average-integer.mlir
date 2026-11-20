// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// An average answers in the type the plan said it would, and the division
// that makes it is that type's own. The plan declares the signature, so
// an average over integers is an integer average: `avg:i64` answers with
// the quotient an i64 holds, which is the quotient rounded towards zero.
//
// Both measures here are over the same ten rows of `lineitem-returns`,
// and neither groups.
//
//   flag  quantity
//      0  10
//      0  20
//      1  5
//      0  7
//      1  NULL
//      1  3
//      0  1
//      1  2
//      0  4
//      1  6

// The quantities are nine values adding to 58, so their average is 58/9
// and an fp64 holds as much of it as an fp64 can.
// CHECK: mean_quantity: double
// CHECK: mean_flag: int64

// CHECK: mean_quantity:
// CHECK: 6.444444444444445

// Five of the ten flags are 1, so the average of them is one half exactly
// — and an i64 cannot hold a half. It answers 0, which is what rounding
// 0.5 towards zero gives, and not the 1 that rounding to nearest would:
// nothing here rounds, the division is simply the one i64s do. A plan
// wanting the half back asks for the average of an fp64 instead, which is
// what the cast in front of the other measure would be for.
// CHECK: mean_flag:
// CHECK: 0

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg in @arithmetic "avg:fp64"
  meld.function @avg_integer in @arithmetic "avg:i64"

  meld.root names ["mean_quantity", "mean_flag"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_quantity"]
        : !meld.relation<i8, !meld.nullable<f64>>

    %summary = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %quantity: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%flag: i8, %quantity: !meld.nullable<f64>):
      %mean_quantity = meld.measure all @avg(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>

      // An average is over what its argument comes to, and its argument
      // is an expression of the row like any other: the flags are i8 and
      // an i64 average adds them up in an i64.
      %wide = meld.cast %flag : i8 to i64 failure error
      %mean_flag = meld.measure all @avg_integer(%wide)
          : (i64) -> !meld.nullable<i64>
      meld.yield %mean_quantity, %mean_flag
          : !meld.nullable<f64>, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<f64>, !meld.nullable<i64>>

    meld.yield %summary
        : !meld.relation<!meld.nullable<f64>, !meld.nullable<i64>>
  }
}
