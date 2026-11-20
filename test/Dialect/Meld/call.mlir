// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// TPC-H Q6's predicate, as calls into Substrait's extension namespaces. The
// dialect carries the keys through and reads nothing out of them.

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "extension:io.substrait:functions_comparison"
  meld.extension_urn @boolean "extension:io.substrait:functions_boolean"
  meld.function @between in @comparison "between:fp64_fp64_fp64"
  meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @and in @boolean "and:bool"

  meld.root names ["l_quantity", "l_discount"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_discount"]
        : !meld.relation<!meld.nullable<f64>, !meld.nullable<f64>>

    %selected = meld.filter %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %discount: !meld.nullable<f64>):
      %low = meld.literal 5.000000e-02 : f64
      %high = meld.literal 7.000000e-02 : f64
      // A call may mix nullable and non-nullable arguments, and its result is
      // nullable because the dialect was told so, not because it worked it out.
      // CHECK: %[[IN_RANGE:.*]] = meld.call @between(
      // CHECK-SAME: : (!meld.nullable<f64>, f64, f64) -> !meld.nullable<i1>
      %in_range = meld.call @between(%discount, %low, %high)
          : (!meld.nullable<f64>, f64, f64) -> !meld.nullable<i1>

      %limit = meld.literal 2.400000e+01 : f64
      // CHECK: %[[SMALL:.*]] = meld.call @lt(
      %small = meld.call @lt(%quantity, %limit)
          : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>

      // CHECK: meld.call @and(%[[IN_RANGE]], %[[SMALL]])
      %keep = meld.call @and(%in_range, %small)
          : (!meld.nullable<i1>, !meld.nullable<i1>) -> !meld.nullable<i1>
      meld.yield %keep : !meld.nullable<i1>
    }

    meld.yield %selected
        : !meld.relation<!meld.nullable<f64>, !meld.nullable<f64>>
  }
}

// A namespace of cuDF's own passes through the same way, options and all.
// CHECK-LABEL: meld.plan version "1.0.0"
meld.plan version "1.0.0" {
  meld.extension_urn @row_ir "urn:meld:cudf:row_ir"
  meld.function @mul_overflow in @row_ir "MUL_OVERFLOW"
  meld.function @cast_scale in @row_ir "CAST"

  meld.root names ["doubled", "scaled"] {
    %t = meld.named_table ["t"] columns ["a", "b"]
        : !meld.relation<!meld.nullable<i64>, i64>

    %projected = meld.project %t {
    ^bb0(%a: !meld.nullable<i64>, %b: i64):
      %two = meld.literal 2 : i64
      // CHECK: meld.call @mul_overflow(
      // CHECK-SAME: options {error_policy = ["NULLIFY"]}
      // CHECK-SAME: : (!meld.nullable<i64>, i64) -> !meld.nullable<i64>
      %doubled = meld.call @mul_overflow(%a, %two)
          options {error_policy = ["NULLIFY"]}
          : (!meld.nullable<i64>, i64) -> !meld.nullable<i64>

      // Several options, and preferences in the order they should be tried.
      // CHECK: meld.call @cast_scale(
      // CHECK-SAME: error_policy = ["NULLIFY", "TRAP"]
      // CHECK-SAME: target_scale = ["-2"]
      %scaled = meld.call @cast_scale(%b)
          options {error_policy = ["NULLIFY", "TRAP"], target_scale = ["-2"]}
          : (i64) -> !meld.nullable<i64>

      meld.yield %doubled, %scaled
          : !meld.nullable<i64>, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>>

    meld.yield %projected
        : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>>
  }
}

// An enum argument stands where the function's definition puts it, and has
// no type: the functional type is of the values alone.
// CHECK-LABEL: meld.plan version "1.1.0"
meld.plan version "1.1.0" {
  meld.extension_urn @datetime "extension:io.substrait:functions_datetime"
  meld.function @extract in @datetime "extract:req_date"
  meld.function @extract_tz in @datetime "extract:req_req_ts_str"
  meld.function @round in @datetime "round_temporal:ts_req_i64_req_ts"

  meld.root names ["year", "week", "rounded"] {
    %t = meld.named_table ["t"] columns ["d", "ts", "zone"]
        : !meld.relation<!meld.date, !meld.timestamp<us>, !meld.varchar>
    %projected = meld.project %t {
    ^bb0(%d: !meld.date, %ts: !meld.timestamp<us>, %zone: !meld.varchar):
      // CHECK: meld.call @extract(YEAR, %{{[[:alnum:]_]+}}) : (!meld.date) -> i64
      %year = meld.call @extract(YEAR, %d) : (!meld.date) -> i64
      // CHECK: meld.call @extract_tz(WEEK, ISO, %{{[[:alnum:]_]+}}, %{{[[:alnum:]_]+}})
      // CHECK-SAME: : (!meld.timestamp<us>, !meld.varchar) -> i64
      %week = meld.call @extract_tz(WEEK, ISO, %ts, %zone)
          : (!meld.timestamp<us>, !meld.varchar) -> i64
      %hour = meld.literal 1 : i64
      // CHECK: meld.call @round(%{{[[:alnum:]_]+}}, FLOOR, %{{[[:alnum:]_]+}}, HOUR, %{{[[:alnum:]_]+}})
      // CHECK-SAME: : (!meld.timestamp<us>, i64, !meld.timestamp<us>) -> !meld.timestamp<us>
      %rounded = meld.call @round(%ts, FLOOR, %hour, HOUR, %ts)
          : (!meld.timestamp<us>, i64, !meld.timestamp<us>) -> !meld.timestamp<us>
      meld.yield %year, %week, %rounded : i64, i64, !meld.timestamp<us>
    } : !meld.relation<i64, i64, !meld.timestamp<us>>
    meld.yield %projected : !meld.relation<i64, i64, !meld.timestamp<us>>
  }
}

// A call with no arguments is still a call; Substrait's `now` is one.
// CHECK-LABEL: meld.plan version "2.0.0"
meld.plan version "2.0.0" {
  meld.extension_urn @datetime "extension:io.substrait:functions_datetime"
  meld.function @now in @datetime "now:"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<!meld.date>
    %projected = meld.project %t {
    ^bb0(%x: !meld.date):
      // CHECK: meld.call @now() : () -> !meld.timestamp<us>
      %now = meld.call @now() : () -> !meld.timestamp<us>
      meld.yield %now : !meld.timestamp<us>
    } : !meld.relation<!meld.timestamp<us>>
    meld.yield %projected : !meld.relation<!meld.timestamp<us>>
  }
}
