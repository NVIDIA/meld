// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// TPC-H Q12's `l_shipmode in ('MAIL', 'SHIP')`, as DuckDB hands an IN-list
// over: one equality a value, or'ed. Beside it, a range between two
// strings of other lengths than any value: "AIR" and "RAIL" are within
// ["AIR", "RAIL"], and "REG AIR" is not, being after "RAIL". The literals'
// bytes sit after their slots in the unit's buffer.
//
// The modes are AIR, MAIL, AIR, RAIL, NULL, TRUCK, REG AIR, é and SHIP, so
// rows 2 and 9 are MAIL or SHIP, and rows 1, 2, 3 and 4 are in the range.

// CHECK: ----
// CHECK: listed:
// CHECK: 11
// CHECK: in_range:
// CHECK: 10

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @boolean
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.function @equal in @comparison "equal:any_any"
  meld.function @between in @comparison "between:any_any_any"
  meld.function @or in @boolean "or:bool"
  meld.function @sum in @arithmetic "sum:i64"

  meld.root names ["listed", "in_range"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_orderkey", "l_shipmode"]
        : !meld.relation<i64, !meld.nullable<!meld.varchar>>

    %flagged = meld.project %lineitem {
    ^bb0(%key: i64, %mode: !meld.nullable<!meld.varchar>):
      %mail = meld.literal #meld.string<"MAIL">
      %ship = meld.literal #meld.string<"SHIP">
      %is_mail = meld.call @equal(%mode, %mail)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %is_ship = meld.call @equal(%mode, %ship)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %listed = meld.call @or(%is_mail, %is_ship)
          : (!meld.nullable<i1>, !meld.nullable<i1>) -> !meld.nullable<i1>
      %low = meld.literal #meld.string<"AIR">
      %high = meld.literal #meld.string<"RAIL">
      %in_range = meld.call @between(%mode, %low, %high)
          : (!meld.nullable<!meld.varchar>, !meld.string, !meld.string) -> !meld.nullable<i1>
      %zero = meld.literal 0 : i64
      %listed_key = meld.if_then {
        meld.yield %listed : !meld.nullable<i1>
      } then {
        meld.yield %key : i64
      } else {
        meld.yield %zero : i64
      }
      %in_range_key = meld.if_then {
        meld.yield %in_range : !meld.nullable<i1>
      } then {
        meld.yield %key : i64
      } else {
        meld.yield %zero : i64
      }
      meld.yield %listed_key, %in_range_key : i64, i64
    } : !meld.relation<i64, i64>

    %totals = meld.aggregate %flagged keys {
    ^bb0(%listed: i64, %in_range: i64):
      meld.yield
    } measures {
    ^bb0(%listed: i64, %in_range: i64):
      %listed_keys = meld.measure all @sum(%listed) : (i64) -> !meld.nullable<i64>
      %in_range_keys = meld.measure all @sum(%in_range) : (i64) -> !meld.nullable<i64>
      meld.yield %listed_keys, %in_range_keys : !meld.nullable<i64>, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>>

    meld.yield %totals : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>>
  }
}
