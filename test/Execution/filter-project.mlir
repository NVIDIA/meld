// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s

// Splitting the input into chunks splits the work between threads, and the
// answer does not depend on how it was split.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s

// TPC-H Q6's shape over the ten rows of Inputs/lineitem.csv, without its
// date predicates. Three rows survive:
//
//   17.0 * ... 0.06 -> 17954.55 * 0.06
//    8.0 * ... 0.05 -> 10210.96 * 0.05
//    2.0 * ... 0.05 ->  2618.42 * 0.05
//
// The rows dropped for being NULL are the point of the other two: a NULL
// quantity is not less than 24, and a NULL discount is not between 0.05 and
// 0.07, so neither row reaches the multiplication.

// The rows are checked one at a time and in order, but not as one run of
// lines: each call of the unit answers with a piece of the result, and
// where the boundaries between those pieces fall is not part of the answer.
// CHECK: revenue: double
// CHECK: 1077.273
// CHECK: 510.548
// CHECK: 130.921

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @boolean
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @between in @comparison "between:fp64_fp64_fp64"
  meld.function @and in @boolean "and:bool"
  meld.function @multiply in @arithmetic "multiply:fp64_fp64"

  meld.root names ["revenue"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount"]
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>>

    %kept = meld.filter %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64,
         %discount: !meld.nullable<f64>):
      %limit = meld.literal 24.0 : f64
      %small = meld.call @lt(%quantity, %limit)
          : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
      %low = meld.literal 0.05 : f64
      %high = meld.literal 0.07 : f64
      %in_range = meld.call @between(%discount, %low, %high)
          : (!meld.nullable<f64>, f64, f64) -> !meld.nullable<i1>
      %both = meld.call @and(%small, %in_range)
          : (!meld.nullable<i1>, !meld.nullable<i1>) -> !meld.nullable<i1>
      meld.yield %both : !meld.nullable<i1>
    }

    %revenue = meld.project %kept {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64,
         %discount: !meld.nullable<f64>):
      %amount = meld.call @multiply(%price, %discount)
          : (f64, !meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %amount : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>

    meld.yield %revenue : !meld.relation<!meld.nullable<f64>>
  }
}
