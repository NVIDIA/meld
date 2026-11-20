// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// TPC-H Q6's shape: filter lineitem, then project one field out of four. The
// result type is written because nothing else implies it.

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.root names ["revenue"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"]
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>,
                         !meld.date>

    %selected = meld.filter %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64,
         %discount: !meld.nullable<f64>, %ship: !meld.date):
      %keep = meld.literal true
      meld.yield %keep : i1
    }

    // CHECK: %[[REVENUE:.*]] = meld.project %{{.*}} {
    // CHECK-NEXT: ^bb0(%{{.*}}: !meld.nullable<f64>, %{{.*}}: f64,
    // CHECK-SAME: %[[DISCOUNT:.*]]: !meld.nullable<f64>, %{{.*}}: !meld.date):
    // CHECK-NEXT: meld.yield %[[DISCOUNT]] : !meld.nullable<f64>
    // CHECK-NEXT: } : !meld.relation<!meld.nullable<f64>>
    %revenue = meld.project %selected {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64,
         %discount: !meld.nullable<f64>, %ship: !meld.date):
      meld.yield %discount : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>

    // CHECK: meld.yield %[[REVENUE]]
    meld.yield %revenue : !meld.relation<!meld.nullable<f64>>
  }
}

// A project may widen, reorder and repeat fields, and mix in literals: that
// is what folding Substrait's emit mapping into the project amounts to.
// CHECK-LABEL: meld.plan version "1.0.0"
meld.plan version "1.0.0" {
  meld.root names ["b", "a", "a_again", "one"] {
    %t = meld.named_table ["t"] columns ["a", "b"] : !meld.relation<i32, f64>
    // CHECK: meld.project %{{.*}} {
    // CHECK-NEXT: ^bb0(%[[A:.*]]: i32, %[[B:.*]]: f64):
    // CHECK-NEXT: %[[ONE:.*]] = meld.literal 1 : i64
    // CHECK-NEXT: meld.yield %[[B]], %[[A]], %[[A]], %[[ONE]] : f64, i32, i32, i64
    // CHECK-NEXT: } : !meld.relation<f64, i32, i32, i64>
    %wide = meld.project %t {
    ^bb0(%a: i32, %b: f64):
      %one = meld.literal 1 : i64
      meld.yield %b, %a, %a, %one : f64, i32, i32, i64
    } : !meld.relation<f64, i32, i32, i64>
    meld.yield %wide : !meld.relation<f64, i32, i32, i64>
  }
}

// A project to no fields keeps the rows and drops every column.
// CHECK-LABEL: meld.plan version "2.0.0"
meld.plan version "2.0.0" {
  meld.root names [] {
    %t = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
    // CHECK: meld.project %{{.*}} {
    // CHECK-NEXT: ^bb0(%{{.*}}: i32):
    // CHECK-NEXT: meld.yield
    // CHECK-NEXT: } : !meld.relation<>
    %none = meld.project %t {
    ^bb0(%a: i32):
      meld.yield
    } : !meld.relation<>
    meld.yield %none : !meld.relation<>
  }
}
