// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s

// An average answers in the type of its values, and the sum it divides
// does not fit there. These five rows are chosen so that it does not:
//
//   flag  partkey       discount
//      0  2000000000    2.0e38
//      0  2000000000    2.0e38
//      0  2000000000    2.0e38
//      1  1500000000    3.0e38
//      1  1500000000    3.0e38
//
// The partkeys add to 9000000000, which is four times what an i32 holds,
// and the discounts to 1.2e39, which is nearly four times what an fp32
// holds. Both averages are comfortably inside their types all the same,
// because an average of values of a type lies between the least and the
// greatest of them. So the sums are kept in an i64 and an fp64 and
// narrowed once the quotient is taken, and an average that was never in
// range of its own type until that last step comes out right.
//
// Every RUN line is run chunked as well, where it matters twice over: each
// call of the unit leaves its own partial sum behind, and the runtime folds
// those, so a sum narrow enough to wrap would wrap in each call separately.

// CHECK: mean_partkey: int32
// CHECK: mean_discount: float

// 9000000000 / 5, which an i32 holds and the sum on the way to it did
// not.
// CHECK: mean_partkey:
// CHECK: 1800000000

// 1.2e39 / 5, which is 2.4e38 to the seven digits an fp32 answers in.
// CHECK: mean_discount:
// CHECK: 2.3999999e+38

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg_i32 in @arithmetic "avg:i32"
  meld.function @avg_fp32 in @arithmetic "avg:fp32"

  meld.root names ["mean_partkey", "mean_discount"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_partkey", "l_discount"]
        : !meld.relation<i32, f32>

    %summary = meld.aggregate %lineitem keys {
    ^bb0(%partkey: i32, %discount: f32):
      meld.yield
    } measures {
    ^bb0(%partkey: i32, %discount: f32):
      %mean_partkey = meld.measure all @avg_i32(%partkey)
          : (i32) -> !meld.nullable<i32>
      %mean_discount = meld.measure all @avg_fp32(%discount)
          : (f32) -> !meld.nullable<f32>
      meld.yield %mean_partkey, %mean_discount
          : !meld.nullable<i32>, !meld.nullable<f32>
    } : !meld.relation<!meld.nullable<i32>, !meld.nullable<f32>>

    meld.yield %summary
        : !meld.relation<!meld.nullable<i32>, !meld.nullable<f32>>
  }
}
