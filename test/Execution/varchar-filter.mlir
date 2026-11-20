// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// The rows whose ship mode sorts at or after their receipt mode: 1, 4 and
// 7, which are the same, and 2 and 8, which sort after. Row 5's NULL ship
// mode compares to NULL, which a filter does not keep.

// CHECK: ----
// CHECK: keys:
// CHECK: 22
// CHECK: rows:
// CHECK: 5

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @gte in @comparison "gte:any_any"
  meld.function @sum in @arithmetic "sum:i64"
  meld.function @count in @aggregate "count:"

  meld.root names ["keys", "rows"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_orderkey", "l_shipmode", "l_receiptmode"]
        : !meld.relation<i64, !meld.nullable<!meld.varchar>, !meld.varchar>

    %kept = meld.filter %lineitem {
    ^bb0(%key: i64, %ship: !meld.nullable<!meld.varchar>, %receipt: !meld.varchar):
      %after = meld.call @gte(%ship, %receipt)
          : (!meld.nullable<!meld.varchar>, !meld.varchar) -> !meld.nullable<i1>
      meld.yield %after : !meld.nullable<i1>
    }

    %totals = meld.aggregate %kept keys {
    ^bb0(%key: i64, %ship: !meld.nullable<!meld.varchar>, %receipt: !meld.varchar):
      meld.yield
    } measures {
    ^bb0(%key: i64, %ship: !meld.nullable<!meld.varchar>, %receipt: !meld.varchar):
      %keys = meld.measure all @sum(%key) : (i64) -> !meld.nullable<i64>
      %rows = meld.measure all @count() : () -> i64
      meld.yield %keys, %rows : !meld.nullable<i64>, i64
    } : !meld.relation<!meld.nullable<i64>, i64>

    meld.yield %totals : !meld.relation<!meld.nullable<i64>, i64>
  }
}
