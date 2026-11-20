// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// TPC-H Q6 finishes with a sum over every row: no keys, one measure.
// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["revenue"] {
    %revenue = meld.named_table ["revenue"] columns ["value"]
        : !meld.relation<!meld.nullable<f64>>

    // CHECK: meld.aggregate %{{.*}} keys {
    // CHECK-NEXT: ^bb0(%{{.*}}: !meld.nullable<f64>):
    // CHECK-NEXT: meld.yield
    // CHECK-NEXT: } measures {
    %total = meld.aggregate %revenue keys {
    ^bb0(%value: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%value: !meld.nullable<f64>):
      // CHECK: meld.measure all @sum(
      // CHECK-SAME: : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %sum = meld.measure all @sum(%value)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %sum : !meld.nullable<f64>
    // CHECK: } : !meld.relation<!meld.nullable<f64>>
    } : !meld.relation<!meld.nullable<f64>>

    meld.yield %total : !meld.relation<!meld.nullable<f64>>
  }
}

// Keys come first in the result, then the measures, which is the order
// Substrait emits them in.
// CHECK-LABEL: meld.plan version "1.0.0"
meld.plan version "1.0.0" {
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:i64"

  meld.root names ["returnflag", "linestatus", "sum_qty", "order_count"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus", "l_quantity", "l_orderkey"]
        : !meld.relation<i8, i8, !meld.nullable<f64>, i64>

    // CHECK: meld.aggregate %{{.*}} keys {
    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>,
         %orderkey: i64):
      // CHECK: meld.yield %{{.*}}, %{{.*}} : i8, i8
      meld.yield %flag, %status : i8, i8
    } measures {
    ^bb0(%flag: i8, %status: i8, %quantity: !meld.nullable<f64>,
         %orderkey: i64):
      %sum = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      // A measure may count each value once, whatever the rows say.
      // CHECK: meld.measure distinct @count(%{{.*}}) : (i64) -> i64
      %orders = meld.measure distinct @count(%orderkey) : (i64) -> i64
      meld.yield %sum, %orders : !meld.nullable<f64>, i64
    // CHECK: } : !meld.relation<i8, i8, !meld.nullable<f64>, i64>
    } : !meld.relation<i8, i8, !meld.nullable<f64>, i64>

    meld.yield %grouped : !meld.relation<i8, i8, !meld.nullable<f64>, i64>
  }
}

// Keys and no measures is a distinct, and the options a measure carries are
// the same preference lists a call carries.
// CHECK-LABEL: meld.plan version "2.0.0"
meld.plan version "2.0.0" {
  meld.extension_urn @row_ir "urn:meld:cudf:row_ir"
  meld.function @sum in @row_ir "SUM"

  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["a"] : !meld.relation<i64>

    // CHECK: meld.aggregate
    %distinct = meld.aggregate %t keys {
    ^bb0(%a: i64):
      meld.yield %a : i64
    } measures {
    ^bb0(%a: i64):
      // CHECK: meld.yield{{$}}
      meld.yield
    } : !meld.relation<i64>

    // CHECK: meld.aggregate
    %summed = meld.aggregate %distinct keys {
    ^bb0(%a: i64):
      meld.yield
    } measures {
    ^bb0(%a: i64):
      // CHECK: meld.measure all @sum(
      // CHECK-SAME: options {error_policy = ["NULLIFY"]}
      %sum = meld.measure all @sum(%a) options {error_policy = ["NULLIFY"]}
          : (i64) -> !meld.nullable<i64>
      meld.yield %sum : !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>>

    meld.yield %summed : !meld.relation<!meld.nullable<i64>>
  }
}
