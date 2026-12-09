// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders-comments.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders-comments.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// The string matches TPC-H asks for: Q13's LIKE '%special%requests%', and
// the prefix, suffix and substring DuckDB makes of Q14's 'PROMO%', Q2's
// '%BRASS' and Q9's '%green%'. `_` stands for one character, of one byte
// or several, and `%` for any run of them, none included.
//
// Every key is a power of two, so the sum of the keys a match keeps says
// which rows it kept:
//
//   '%special%requests%'  1 + 2 + 1024   "requests special" is the wrong way round
//   starts with PROMO     8 + 32         the whole of "PROMO" too
//   ends with BRASS       8 + 512
//   contains green        64
//   'a_c'                 128 + 2048     not "ac", nor "a日本c"
//   'a%c'                 128 + 256 + 2048 + 4096
//
// Row 16's comment is NULL, which matches nothing.

// CHECK: ----
// CHECK: special_requests:
// CHECK: 1027
// CHECK: promo:
// CHECK: 40
// CHECK: brass:
// CHECK: 520
// CHECK: green:
// CHECK: 64
// CHECK: one_between:
// CHECK: 2176
// CHECK: any_between:
// CHECK: 6528

meld.plan version "0.99.0" {
  meld.extension_urn @string
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_string.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.function @like in @string "like:str_str"
  meld.function @starts_with in @string "starts_with:str_str"
  meld.function @ends_with in @string "ends_with:str_str"
  meld.function @contains in @string "contains:str_str"
  meld.function @sum in @arithmetic "sum:i64"

  meld.root names ["special_requests", "promo", "brass", "green", "one_between", "any_between"] {
    %orders = meld.named_table ["tpch", "orders"] columns ["o_orderkey", "o_comment"]
        : !meld.relation<i64, !meld.nullable<!meld.varchar>>

    %matched = meld.project %orders {
    ^bb0(%key: i64, %comment: !meld.nullable<!meld.varchar>):
      %zero = meld.literal 0 : i64
      %special = meld.literal #meld.string<"%special%requests%">
      %promo = meld.literal #meld.string<"PROMO">
      %brass = meld.literal #meld.string<"BRASS">
      %green = meld.literal #meld.string<"green">
      %one = meld.literal #meld.string<"a_c">
      %any = meld.literal #meld.string<"a%c">
      %is_special = meld.call @like(%comment, %special)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %is_promo = meld.call @starts_with(%comment, %promo)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %is_brass = meld.call @ends_with(%comment, %brass)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %is_green = meld.call @contains(%comment, %green)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %is_one = meld.call @like(%comment, %one)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %is_any = meld.call @like(%comment, %any)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %special_key = meld.if_then {
        meld.yield %is_special : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %promo_key = meld.if_then {
        meld.yield %is_promo : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %brass_key = meld.if_then {
        meld.yield %is_brass : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %green_key = meld.if_then {
        meld.yield %is_green : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %one_key = meld.if_then {
        meld.yield %is_one : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %any_key = meld.if_then {
        meld.yield %is_any : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      meld.yield %special_key, %promo_key, %brass_key, %green_key, %one_key, %any_key
          : i64, i64, i64, i64, i64, i64
    } : !meld.relation<i64, i64, i64, i64, i64, i64>

    %totals = meld.aggregate %matched keys {
    ^bb0(%a: i64, %b: i64, %c: i64, %d: i64, %e: i64, %f: i64):
      meld.yield
    } measures {
    ^bb0(%a: i64, %b: i64, %c: i64, %d: i64, %e: i64, %f: i64):
      %sa = meld.measure all @sum(%a) : (i64) -> !meld.nullable<i64>
      %sb = meld.measure all @sum(%b) : (i64) -> !meld.nullable<i64>
      %sc = meld.measure all @sum(%c) : (i64) -> !meld.nullable<i64>
      %sd = meld.measure all @sum(%d) : (i64) -> !meld.nullable<i64>
      %se = meld.measure all @sum(%e) : (i64) -> !meld.nullable<i64>
      %sf = meld.measure all @sum(%f) : (i64) -> !meld.nullable<i64>
      meld.yield %sa, %sb, %sc, %sd, %se, %sf
          : !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>,
            !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>,
                       !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>>

    meld.yield %totals
        : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>,
                         !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>>
  }
}
