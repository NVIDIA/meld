// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.orders=%S/Inputs/order-dates.csv | FileCheck %s
// RUN: meld-run %s --table tpch.orders=%S/Inputs/order-dates.csv \
// RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s

// Q7, Q8 and Q9's `extract(year FROM ...)`, at the days a year turns on, a
// leap day, a year a century leaps in and one it does not, and before the
// epoch. A NULL date has a NULL year.

// CHECK: ----
// CHECK: o_year:
// CHECK: 1995
// CHECK: 1994
// CHECK: 1996
// CHECK: 2000
// CHECK: 1969
// CHECK: 1900
// CHECK: null
// CHECK: 1970
// CHECK: 2100

meld.plan version "0.99.0" {
  meld.extension_urn @datetime
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_datetime.yaml"
  meld.function @extract in @datetime "extract:req_date"

  meld.root names ["o_orderkey", "o_year"] {
    %orders = meld.named_table ["tpch", "orders"] columns ["o_orderkey", "o_orderdate"]
        : !meld.relation<i64, !meld.nullable<!meld.date>>

    %years = meld.project %orders {
    ^bb0(%key: i64, %date: !meld.nullable<!meld.date>):
      %year = meld.call @extract(YEAR, %date)
          : (!meld.nullable<!meld.date>) -> !meld.nullable<i64>
      meld.yield %key, %year : i64, !meld.nullable<i64>
    } : !meld.relation<i64, !meld.nullable<i64>>

    meld.yield %years : !meld.relation<i64, !meld.nullable<i64>>
  }
}
