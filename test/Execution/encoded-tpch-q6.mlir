// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// TPC-H Q6 over a lineitem whose every column is encoded agrees with the
// same lineitem plain, whole or in fragments. Prices are in cents and
// discounts in percent, so the sum is exact and the answers are compared
// byte for byte.

// RUN: %python %S/Inputs/lineitem-integers.py 5000 > %t.csv
// RUN: meld-run %s --table tpch.lineitem=%t.csv > %t.plain
// RUN: FileCheck %s < %t.plain
// RUN: meld-run %s --table tpch.lineitem=%t.csv \
// RUN:   --codec-schemes %S/Inputs/lineitem-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=quantity \
// RUN:   --encode tpch.lineitem.l_extendedprice=price \
// RUN:   --encode tpch.lineitem.l_discount=discount \
// RUN:   --encode tpch.lineitem.l_shipdate=shipdate > %t.encoded
// RUN: diff %t.plain %t.encoded

// Fragments of a chunk each, and a cap that is not a whole number of
// chunks, which is rounded down to one.
// RUN: meld-run %s --table tpch.lineitem=%t.csv --chunk-rows 1024 --jobs 3 \
// RUN:   --codec-schemes %S/Inputs/lineitem-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=quantity \
// RUN:   --encode tpch.lineitem.l_extendedprice=price \
// RUN:   --encode tpch.lineitem.l_discount=discount \
// RUN:   --encode tpch.lineitem.l_shipdate=shipdate > %t.fragments
// RUN: diff %t.plain %t.fragments
// RUN: meld-run %s --table tpch.lineitem=%t.csv --chunk-rows 1500 --jobs 2 \
// RUN:   --codec-schemes %S/Inputs/lineitem-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=quantity \
// RUN:   --encode tpch.lineitem.l_shipdate=shipdate > %t.rounded
// RUN: diff %t.plain %t.rounded

// CHECK: revenue: int64
// CHECK: 2467353405

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @boolean
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.function @gte in @comparison "gte:date_date"
  meld.function @lt_date in @comparison "lt:date_date"
  meld.function @lt in @comparison "lt:i32_i32"
  meld.function @between in @comparison "between:i64_i64_i64"
  meld.function @and in @boolean "and:bool"
  meld.function @multiply in @arithmetic "multiply:i64_i64"
  meld.function @sum in @arithmetic "sum:i64"

  meld.root names ["revenue"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"]
        : !meld.relation<!meld.nullable<i32>, i64, i64, !meld.date>

    %kept = meld.filter %lineitem {
    ^bb0(%quantity: !meld.nullable<i32>, %price: i64, %discount: i64,
         %shipdate: !meld.date):
      %from = meld.literal #meld.date<"1994-01-01">
      %to = meld.literal #meld.date<"1995-01-01">
      %after = meld.call @gte(%shipdate, %from) : (!meld.date, !meld.date) -> i1
      %before = meld.call @lt_date(%shipdate, %to) : (!meld.date, !meld.date) -> i1
      %limit = meld.literal 24 : i32
      %small = meld.call @lt(%quantity, %limit)
          : (!meld.nullable<i32>, i32) -> !meld.nullable<i1>
      %low = meld.literal 5 : i64
      %high = meld.literal 7 : i64
      %in_range = meld.call @between(%discount, %low, %high) : (i64, i64, i64) -> i1
      %dates = meld.call @and(%after, %before) : (i1, i1) -> i1
      %rest = meld.call @and(%small, %in_range)
          : (!meld.nullable<i1>, i1) -> !meld.nullable<i1>
      %both = meld.call @and(%dates, %rest)
          : (i1, !meld.nullable<i1>) -> !meld.nullable<i1>
      meld.yield %both : !meld.nullable<i1>
    }

    %amounts = meld.project %kept {
    ^bb0(%quantity: !meld.nullable<i32>, %price: i64, %discount: i64,
         %shipdate: !meld.date):
      %amount = meld.call @multiply(%price, %discount) : (i64, i64) -> i64
      meld.yield %amount : i64
    } : !meld.relation<i64>

    %revenue = meld.aggregate %amounts keys {
    ^bb0(%amount: i64):
      meld.yield
    } measures {
    ^bb0(%amount: i64):
      %total = meld.measure all @sum(%amount) : (i64) -> !meld.nullable<i64>
      meld.yield %total : !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>>

    meld.yield %revenue : !meld.relation<!meld.nullable<i64>>
  }
}
