// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// An average per group of values whose sums do not fit the type the
// average answers in, which is where the widening has to be agreed on
// rather than merely applied: the sum of a group is a slot of the group
// table, so the lowering writing the slot and the runtime reading it have
// to hold the same view of how wide that slot is. A disagreement here is
// not a wrong answer but a misread buffer.
//
//   flag  partkey       discount
//      0  2000000000    2.0e38
//      0  2000000000    2.0e38
//      0  2000000000    2.0e38
//      1  1500000000    3.0e38
//      1  1500000000    3.0e38
//
// Both groups overflow both narrow types: the partkeys add to 6000000000
// and 3000000000 where an i32 stops at 2147483647, and the discounts to
// 6.0e38 in each group where an fp32 stops near 3.4e38.

// CHECK: flag: int8 not null
// CHECK: mean_partkey: int32
// CHECK: mean_discount: float

// CHECK:      flag:
// CHECK:      0,
// CHECK-NEXT: 1

// 6000000000/3 and 3000000000/2, neither sum being a number an i32 could
// have held on the way.
// CHECK:      mean_partkey:
// CHECK:      2000000000,
// CHECK-NEXT: 1500000000

// 6.0e38/3 and 6.0e38/2, to the precision an fp32 answers in.
// CHECK:      mean_discount:
// CHECK:      2e+38,
// CHECK-NEXT: 3e+38

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg_i32 in @arithmetic "avg:i32"
  meld.function @avg_fp32 in @arithmetic "avg:fp32"

  meld.root names ["flag", "mean_partkey", "mean_discount"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_partkey", "l_discount"]
        : !meld.relation<i8, i32, f32>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %partkey: i32, %discount: f32):
      meld.yield %flag : i8
    } measures {
    ^bb0(%flag: i8, %partkey: i32, %discount: f32):
      %mean_partkey = meld.measure all @avg_i32(%partkey)
          : (i32) -> !meld.nullable<i32>
      %mean_discount = meld.measure all @avg_fp32(%discount)
          : (f32) -> !meld.nullable<f32>
      meld.yield %mean_partkey, %mean_discount
          : !meld.nullable<i32>, !meld.nullable<f32>
    } : !meld.relation<i8, !meld.nullable<i32>, !meld.nullable<f32>>

    %ordered = meld.sort %grouped {
    ^bb0(%flag: i8, %mean_partkey: !meld.nullable<i32>, %mean_discount: !meld.nullable<f32>):
      meld.yield %flag : i8
    } directions [asc_nulls_last]

    meld.yield %ordered : !meld.relation<i8, !meld.nullable<i32>, !meld.nullable<f32>>
  }
}
