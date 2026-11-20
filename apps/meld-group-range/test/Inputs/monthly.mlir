// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Sales by month: one integer key whose range is known before the query,
// which is the whole case for addressing that range directly.

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["month", "total", "orders"] {
    %sales = meld.named_table ["sales"]
        columns ["o_month", "o_total"]
        : !meld.relation<i32, !meld.nullable<f64>>

    %grouped = meld.aggregate %sales keys {
    ^bb0(%month: i32, %total: !meld.nullable<f64>):
      meld.yield %month : i32
    } measures {
    ^bb0(%month: i32, %total: !meld.nullable<f64>):
      %sum = meld.measure all @sum(%total)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %orders = meld.measure all @count(%total)
          : (!meld.nullable<f64>) -> i64
      meld.yield %sum, %orders : !meld.nullable<f64>, i64
    } : !meld.relation<i32, !meld.nullable<f64>, i64>

    %ordered = meld.sort %grouped {
    ^bb0(%month: i32, %total: !meld.nullable<f64>, %orders: i64):
      meld.yield %month : i32
    } directions [asc_nulls_last]

    meld.yield %ordered : !meld.relation<i32, !meld.nullable<f64>, i64>
  }
}
