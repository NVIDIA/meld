// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Grouped by two keys, which a directly addressed table has no answer
// for: there is one range and a slot is one offset into it.

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["month", "orders"] {
    %sales = meld.named_table ["sales"]
        columns ["o_month", "o_total"]
        : !meld.relation<i32, !meld.nullable<f64>>

    %grouped = meld.aggregate %sales keys {
    ^bb0(%month: i32, %total: !meld.nullable<f64>):
      meld.yield %month, %month : i32, i32
    } measures {
    ^bb0(%month: i32, %total: !meld.nullable<f64>):
      %orders = meld.measure all @count(%total)
          : (!meld.nullable<f64>) -> i64
      meld.yield %orders : i64
    } : !meld.relation<i32, i32, i64>

    %chosen = meld.project %grouped {
    ^bb0(%month: i32, %again: i32, %orders: i64):
      meld.yield %month, %orders : i32, i64
    } : !meld.relation<i32, i64>

    %ordered = meld.sort %chosen {
    ^bb0(%month: i32, %orders: i64):
      meld.yield %month : i32
    } directions [asc_nulls_last]

    meld.yield %ordered : !meld.relation<i32, i64>
  }
}
