// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// The input's schema is stated once, by the region's block arguments; the
// filter's own type is the relation of those, and is not printed again.

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.root names ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"]
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>,
                         !meld.date>

    // CHECK: %[[SELECTED:.*]] = meld.filter %[[LINEITEM:.*]] {
    // CHECK-NEXT: ^bb0(%{{.*}}: !meld.nullable<f64>, %{{.*}}: f64,
    // CHECK-SAME: %{{.*}}: !meld.nullable<f64>, %{{.*}}: !meld.date):
    %selected = meld.filter %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64,
         %discount: !meld.nullable<f64>, %ship: !meld.date):
      // A condition may be NULL, and a NULL condition drops the row.
      // CHECK: meld.yield %{{.*}} : !meld.nullable<i1>
      %keep = meld.null : !meld.nullable<i1>
      meld.yield %keep : !meld.nullable<i1>
    }

    // CHECK: meld.yield %[[SELECTED]]
    meld.yield %selected
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>,
                         !meld.date>
  }
}

// A condition that cannot be NULL is a plain i1.
// CHECK-LABEL: meld.plan version "1.0.0"
meld.plan version "1.0.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i1>
    // CHECK: meld.filter
    // CHECK-NEXT: ^bb0(%[[X:.*]]: i1):
    // CHECK-NEXT: meld.yield %[[X]] : i1
    %kept = meld.filter %t {
    ^bb0(%x: i1):
      meld.yield %x : i1
    }
    meld.yield %kept : !meld.relation<i1>
  }
}

// A filter over a relation with no fields takes no block arguments.
// CHECK-LABEL: meld.plan version "2.0.0"
meld.plan version "2.0.0" {
  meld.root names [] {
    %t = meld.named_table ["t"] columns [] : !meld.relation<>
    // CHECK: meld.filter %{{.*}} {
    // CHECK-NEXT: %[[TRUE:.*]] = meld.literal true
    // CHECK-NEXT: meld.yield %[[TRUE]] : i1
    %kept = meld.filter %t {
      %true = meld.literal true
      meld.yield %true : i1
    }
    meld.yield %kept : !meld.relation<>
  }
}
