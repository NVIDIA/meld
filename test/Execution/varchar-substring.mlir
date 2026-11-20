// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.customer=%S/Inputs/customer-phones.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.customer=%S/Inputs/customer-phones.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// Q22's `substring(c_phone, 1, 2) IN ('13', '31', '23')`, and the rest of
// what DuckDB's `substring` does: counting characters rather than bytes, an
// offset counted back from the end or of 0, a negative count taking the
// characters before the offset, no count taking the rest, and a range past
// the end taking nothing.
//
// Every key is a power of two, so the sum of the keys a match keeps says
// which rows it kept:
//
//   country      1 + 2 + 4 + 128   not "1" of row 32
//   by_character 64                "ü3" is two characters of three bytes
//   from_end     1
//   at_zero      1 + 32 + 128      offset 0 is before the first character
//   backwards    1 + 128           the two before the third
//   rest         4
//   past_end     32 + 128          and not row 16, whose phone is NULL

// CHECK: ----
// CHECK: country:
// CHECK: 135
// CHECK: by_character:
// CHECK: 64
// CHECK: from_end:
// CHECK: 1
// CHECK: at_zero:
// CHECK: 161
// CHECK: backwards:
// CHECK: 129
// CHECK: rest:
// CHECK: 4
// CHECK: past_end:
// CHECK: 160

meld.plan version "0.99.0" {
  meld.extension_urn @string
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_string.yaml"
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @boolean
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.function @substring in @string "substring:str_i64_i64"
  meld.function @substring_rest in @string "substring:str_i32"
  meld.function @equal in @comparison "equal:any_any"
  meld.function @or in @boolean "or:bool"
  meld.function @sum in @arithmetic "sum:i64"

  meld.root names ["country", "by_character", "from_end", "at_zero", "backwards", "rest",
                   "past_end"] {
    %customer = meld.named_table ["tpch", "customer"] columns ["c_custkey", "c_phone"]
        : !meld.relation<i64, !meld.nullable<!meld.varchar>>

    %matched = meld.project %customer {
    ^bb0(%key: i64, %phone: !meld.nullable<!meld.varchar>):
      %zero = meld.literal 0 : i64
      %one = meld.literal 1 : i64
      %two = meld.literal 2 : i64
      %three = meld.literal 3 : i64
      %five = meld.literal 5 : i64
      %minus_two = meld.literal -2 : i64
      %minus_four = meld.literal -4 : i64
      %four = meld.literal 4 : i32

      %first_two = meld.call @substring(%phone, %one, %two)
          : (!meld.nullable<!meld.varchar>, i64, i64) -> !meld.nullable<!meld.varchar>
      %c13 = meld.literal #meld.string<"13">
      %c31 = meld.literal #meld.string<"31">
      %c23 = meld.literal #meld.string<"23">
      %is13 = meld.call @equal(%first_two, %c13)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %is31 = meld.call @equal(%first_two, %c31)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %is23 = meld.call @equal(%first_two, %c23)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %is_country = meld.call @or(%is13, %is31, %is23)
          : (!meld.nullable<i1>, !meld.nullable<i1>, !meld.nullable<i1>) -> !meld.nullable<i1>

      %umlaut = meld.literal #meld.string<"ü3">
      %is_umlaut = meld.call @equal(%first_two, %umlaut)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>

      %near_end = meld.call @substring(%phone, %minus_four, %three)
          : (!meld.nullable<!meld.varchar>, i64, i64) -> !meld.nullable<!meld.varchar>
      %c597 = meld.literal #meld.string<"597">
      %is_near_end = meld.call @equal(%near_end, %c597)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>

      %from_zero = meld.call @substring(%phone, %zero, %two)
          : (!meld.nullable<!meld.varchar>, i64, i64) -> !meld.nullable<!meld.varchar>
      %c1 = meld.literal #meld.string<"1">
      %is_from_zero = meld.call @equal(%from_zero, %c1)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>

      %before = meld.call @substring(%phone, %three, %minus_two)
          : (!meld.nullable<!meld.varchar>, i64, i64) -> !meld.nullable<!meld.varchar>
      %is_before = meld.call @equal(%before, %c13)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>

      %after = meld.call @substring_rest(%phone, %four)
          : (!meld.nullable<!meld.varchar>, i32) -> !meld.nullable<!meld.varchar>
      %tail = meld.literal #meld.string<"768-687-3665">
      %is_after = meld.call @equal(%after, %tail)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>

      %beyond = meld.call @substring(%phone, %three, %five)
          : (!meld.nullable<!meld.varchar>, i64, i64) -> !meld.nullable<!meld.varchar>
      %empty = meld.literal #meld.string<"">
      %is_beyond = meld.call @equal(%beyond, %empty)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>

      %country_key = meld.if_then {
        meld.yield %is_country : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %umlaut_key = meld.if_then {
        meld.yield %is_umlaut : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %near_end_key = meld.if_then {
        meld.yield %is_near_end : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %from_zero_key = meld.if_then {
        meld.yield %is_from_zero : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %before_key = meld.if_then {
        meld.yield %is_before : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %after_key = meld.if_then {
        meld.yield %is_after : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      %beyond_key = meld.if_then {
        meld.yield %is_beyond : !meld.nullable<i1>
      } then { meld.yield %key : i64 } else { meld.yield %zero : i64 }
      meld.yield %country_key, %umlaut_key, %near_end_key, %from_zero_key, %before_key,
          %after_key, %beyond_key : i64, i64, i64, i64, i64, i64, i64
    } : !meld.relation<i64, i64, i64, i64, i64, i64, i64>

    %totals = meld.aggregate %matched keys {
    ^bb0(%a: i64, %b: i64, %c: i64, %d: i64, %e: i64, %f: i64, %g: i64):
      meld.yield
    } measures {
    ^bb0(%a: i64, %b: i64, %c: i64, %d: i64, %e: i64, %f: i64, %g: i64):
      %sa = meld.measure all @sum(%a) : (i64) -> !meld.nullable<i64>
      %sb = meld.measure all @sum(%b) : (i64) -> !meld.nullable<i64>
      %sc = meld.measure all @sum(%c) : (i64) -> !meld.nullable<i64>
      %sd = meld.measure all @sum(%d) : (i64) -> !meld.nullable<i64>
      %se = meld.measure all @sum(%e) : (i64) -> !meld.nullable<i64>
      %sf = meld.measure all @sum(%f) : (i64) -> !meld.nullable<i64>
      %sg = meld.measure all @sum(%g) : (i64) -> !meld.nullable<i64>
      meld.yield %sa, %sb, %sc, %sd, %se, %sf, %sg
          : !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>,
            !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>,
                       !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>,
                       !meld.nullable<i64>>

    meld.yield %totals
        : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>,
                         !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<i64>,
                         !meld.nullable<i64>>
  }
}
