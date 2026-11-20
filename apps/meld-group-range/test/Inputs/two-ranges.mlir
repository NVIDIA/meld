// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Two roots over the same table, each grouping by a dense column of its
// own: months run from 1 to 12 and quarters from 1 to 4. Neither root
// says so, and one registration serves both — the range each is sized
// from is the one its own key column carries.

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["month", "total"] {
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
      meld.yield %sum : !meld.nullable<f64>
    } : !meld.relation<i32, !meld.nullable<f64>>

    %ordered = meld.sort %grouped {
    ^bb0(%month: i32, %total: !meld.nullable<f64>):
      meld.yield %month : i32
    } directions [asc_nulls_last]

    meld.yield %ordered : !meld.relation<i32, !meld.nullable<f64>>
  }

  meld.root names ["quarter", "total"] {
    %sales = meld.named_table ["sales"]
        columns ["o_quarter", "o_total"]
        : !meld.relation<i32, !meld.nullable<f64>>

    %grouped = meld.aggregate %sales keys {
    ^bb0(%quarter: i32, %total: !meld.nullable<f64>):
      meld.yield %quarter : i32
    } measures {
    ^bb0(%quarter: i32, %total: !meld.nullable<f64>):
      %sum = meld.measure all @sum(%total)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %sum : !meld.nullable<f64>
    } : !meld.relation<i32, !meld.nullable<f64>>

    %ordered = meld.sort %grouped {
    ^bb0(%quarter: i32, %total: !meld.nullable<f64>):
      meld.yield %quarter : i32
    } directions [asc_nulls_last]

    meld.yield %ordered : !meld.relation<i32, !meld.nullable<f64>>
  }
}
