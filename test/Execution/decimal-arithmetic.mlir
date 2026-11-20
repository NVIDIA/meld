// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// TPC-H Q6's filter and Q1's charge over decimals, as DuckDB types them.
// The bounds are of other scales than the columns, so comparing them
// rescales one side or the other: 24 is compared as 24.00 and 0.07 as
// 0.070. A product's scale is the sum of its operands', which takes it
// past 18 digits and into 128 bits.
//
// Three rows survive the filter, and their exact products are the answer:
//
//   17954.55 * 0.06 = 1077.2730    17954.55 * (1.00 - 0.06) = 16877.2770
//   10210.96 * 0.05 =  510.5480    10210.96 * (1.00 - 0.05) =  9700.4120
//    2618.42 * 0.05 =  130.9210     2618.42 * (1.00 - 0.05) =  2487.4990

// CHECK: revenue: decimal128(30, 4)
// CHECK: charge: decimal128(31, 4)
// CHECK: 1077.2730
// CHECK: 510.5480
// CHECK: 130.9210
// CHECK: 16877.2770
// CHECK: 9700.4120
// CHECK: 2487.4990

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @boolean
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic_decimal.yaml"
  meld.function @lt in @comparison "lt:any_any"
  meld.function @between in @comparison "between:any_any_any"
  meld.function @and in @boolean "and:bool"
  meld.function @subtract in @arithmetic "subtract:dec_dec"
  meld.function @multiply in @arithmetic "multiply:dec_dec"

  meld.root names ["revenue", "charge"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount"]
        : !meld.relation<!meld.nullable<!meld.decimal<15, 2>>, !meld.decimal<15, 2>,
                         !meld.nullable<!meld.decimal<15, 2>>>

    %kept = meld.filter %lineitem {
    ^bb0(%quantity: !meld.nullable<!meld.decimal<15, 2>>, %price: !meld.decimal<15, 2>,
         %discount: !meld.nullable<!meld.decimal<15, 2>>):
      %limit = meld.literal #meld.decimal<2, "24">
      %small = meld.call @lt(%quantity, %limit)
          : (!meld.nullable<!meld.decimal<15, 2>>, !meld.decimal<2, 0>) -> !meld.nullable<i1>
      %low = meld.literal #meld.decimal<3, "0.050">
      %high = meld.literal #meld.decimal<3, "0.07">
      %in_range = meld.call @between(%discount, %low, %high)
          : (!meld.nullable<!meld.decimal<15, 2>>, !meld.decimal<3, 3>, !meld.decimal<3, 2>)
          -> !meld.nullable<i1>
      %both = meld.call @and(%small, %in_range)
          : (!meld.nullable<i1>, !meld.nullable<i1>) -> !meld.nullable<i1>
      meld.yield %both : !meld.nullable<i1>
    }

    %projected = meld.project %kept {
    ^bb0(%quantity: !meld.nullable<!meld.decimal<15, 2>>, %price: !meld.decimal<15, 2>,
         %discount: !meld.nullable<!meld.decimal<15, 2>>):
      %revenue = meld.call @multiply(%price, %discount)
          : (!meld.decimal<15, 2>, !meld.nullable<!meld.decimal<15, 2>>)
          -> !meld.nullable<!meld.decimal<30, 4>>
      %one = meld.literal #meld.decimal<15, "1.00">
      %kept_share = meld.call @subtract(%one, %discount)
          : (!meld.decimal<15, 2>, !meld.nullable<!meld.decimal<15, 2>>)
          -> !meld.nullable<!meld.decimal<16, 2>>
      %charge = meld.call @multiply(%price, %kept_share)
          : (!meld.decimal<15, 2>, !meld.nullable<!meld.decimal<16, 2>>)
          -> !meld.nullable<!meld.decimal<31, 4>>
      meld.yield %revenue, %charge
          : !meld.nullable<!meld.decimal<30, 4>>, !meld.nullable<!meld.decimal<31, 4>>
    } : !meld.relation<!meld.nullable<!meld.decimal<30, 4>>,
                       !meld.nullable<!meld.decimal<31, 4>>>

    meld.yield %projected
        : !meld.relation<!meld.nullable<!meld.decimal<30, 4>>,
                         !meld.nullable<!meld.decimal<31, 4>>>
  }
}
