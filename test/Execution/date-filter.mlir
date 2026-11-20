// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A date range, which is the shape TPC-H asks about a shipping date with:
// closed at the bottom and open at the top, so that two ranges meeting at a
// day do not both hold it.
//
// Both ends are a day away from a row, so a comparison that is off by one or
// that reads the wrong way round changes the answer: 1993-12-31 sits just
// below the range and 1995-01-01 is the day the range stops before.

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s

// Every row but 39620.34, shipped on 1993-12-31, and 15964.03, shipped on
// 1995-01-01.
// CHECK: shipped: double
// CHECK: 180328.71

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @boolean
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.function @gte in @comparison "gte:date_date"
  meld.function @lt in @comparison "lt:date_date"
  meld.function @and in @boolean "and:bool"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["shipped"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_extendedprice", "l_shipdate"]
        : !meld.relation<f64, !meld.date>

    %kept = meld.filter %lineitem {
    ^bb0(%price: f64, %shipdate: !meld.date):
      %from = meld.literal #meld.date<"1994-01-01">
      %to = meld.literal #meld.date<"1995-01-01">
      %at_least = meld.call @gte(%shipdate, %from)
          : (!meld.date, !meld.date) -> i1
      %before = meld.call @lt(%shipdate, %to)
          : (!meld.date, !meld.date) -> i1
      %within = meld.call @and(%at_least, %before) : (i1, i1) -> i1
      meld.yield %within : i1
    }

    %prices = meld.project %kept {
    ^bb0(%price: f64, %shipdate: !meld.date):
      meld.yield %price : f64
    } : !meld.relation<f64>

    %shipped = meld.aggregate %prices keys {
    ^bb0(%price: f64):
      meld.yield
    } measures {
    ^bb0(%price: f64):
      %total = meld.measure all @sum(%price) : (f64) -> !meld.nullable<f64>
      meld.yield %total : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>

    meld.yield %shipped : !meld.relation<!meld.nullable<f64>>
  }
}
