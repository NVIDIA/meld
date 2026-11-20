// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s

// Literals of every width a unit loads, in one buffer, so that a byte, a
// word and a boolean laid out one after another leave padding between them.
// Reading any of them a byte early or a byte wide would answer differently
// here, because every condition below turns rows away:
//
//   flag  partkey       discount
//      0  2000000000    2.0e38
//      0  2000000000    2.0e38
//      0  2000000000    2.0e38
//      1  1500000000    3.0e38
//      1  1500000000    3.0e38
//
// The flag picks out the last two rows, the partkey and the discount pick
// out the same two from the other side, and a boolean is the one value
// whose slot is wider than the value in it.

// CHECK: lines: int64
// CHECK: 2

// The second root is the first with its boolean the other way round: the
// same code over a buffer differing in one byte, and no row gets past.

// CHECK: lines: int64
// CHECK: 0

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.extension_urn @boolean "urn:boolean"
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @eq_i8 in @comparison "equal:i8_i8"
  meld.function @lt_i32 in @comparison "lt:i32_i32"
  meld.function @gt_fp32 in @comparison "gt:fp32_fp32"
  meld.function @and in @boolean "and:bool"
  meld.function @count in @arithmetic "count:i32"

  meld.root names ["lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_partkey", "l_discount"]
        : !meld.relation<i8, i32, f32>

    %kept = meld.filter %lineitem {
    ^bb0(%flag: i8, %partkey: i32, %discount: f32):
      %returned = meld.literal 1 : i8
      %ceiling = meld.literal 2000000000 : i32
      %always = meld.literal true
      %floor = meld.literal 2.500000e+38 : f32
      %is_returned = meld.call @eq_i8(%flag, %returned) : (i8, i8) -> i1
      %small = meld.call @lt_i32(%partkey, %ceiling) : (i32, i32) -> i1
      %dear = meld.call @gt_fp32(%discount, %floor) : (f32, f32) -> i1
      %all = meld.call @and(%is_returned, %small, %always, %dear)
          : (i1, i1, i1, i1) -> i1
      meld.yield %all : i1
    }

    %tally = meld.aggregate %kept keys {
    ^bb0(%flag: i8, %partkey: i32, %discount: f32):
      meld.yield
    } measures {
    ^bb0(%flag: i8, %partkey: i32, %discount: f32):
      %lines = meld.measure all @count(%partkey) : (i32) -> i64
      meld.yield %lines : i64
    } : !meld.relation<i64>

    meld.yield %tally : !meld.relation<i64>
  }

  meld.root names ["lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_partkey", "l_discount"]
        : !meld.relation<i8, i32, f32>

    %kept = meld.filter %lineitem {
    ^bb0(%flag: i8, %partkey: i32, %discount: f32):
      %returned = meld.literal 1 : i8
      %ceiling = meld.literal 2000000000 : i32
      %never = meld.literal false
      %floor = meld.literal 2.500000e+38 : f32
      %is_returned = meld.call @eq_i8(%flag, %returned) : (i8, i8) -> i1
      %small = meld.call @lt_i32(%partkey, %ceiling) : (i32, i32) -> i1
      %dear = meld.call @gt_fp32(%discount, %floor) : (f32, f32) -> i1
      %all = meld.call @and(%is_returned, %small, %never, %dear)
          : (i1, i1, i1, i1) -> i1
      meld.yield %all : i1
    }

    %tally = meld.aggregate %kept keys {
    ^bb0(%flag: i8, %partkey: i32, %discount: f32):
      meld.yield
    } measures {
    ^bb0(%flag: i8, %partkey: i32, %discount: f32):
      %lines = meld.measure all @count(%partkey) : (i32) -> i64
      meld.yield %lines : i64
    } : !meld.relation<i64>

    meld.yield %tally : !meld.relation<i64>
  }
}
