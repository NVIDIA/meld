// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// TPC-H Q6, without its date range: filter lineitem, multiply, sum. One
// number comes out, and it is the same number however the input is split.

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s

// 17954.55 * 0.06 + 10210.96 * 0.05 + 2618.42 * 0.05
// CHECK: revenue: double
// CHECK: 1718.742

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
  meld.function @sum in @arithmetic "sum:fp64"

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

    %amounts = meld.project %kept {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64,
         %discount: !meld.nullable<f64>):
      %amount = meld.call @multiply(%price, %discount)
          : (f64, !meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %amount : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>

    %revenue = meld.aggregate %amounts keys {
    ^bb0(%amount: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%amount: !meld.nullable<f64>):
      %total = meld.measure all @sum(%amount)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %total : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>

    meld.yield %revenue : !meld.relation<!meld.nullable<f64>>
  }
}
