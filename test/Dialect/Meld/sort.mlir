// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// The input's schema is stated once, by the region's block arguments, and a
// sort rearranges rows rather than fields, so its own type is the relation
// of those and is not printed again — both as in a filter.

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.root names ["l_quantity", "l_extendedprice", "l_shipdate"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_shipdate"]
        : !meld.relation<!meld.nullable<f64>, f64, !meld.date>

    // CHECK: %[[ORDERED:.*]] = meld.sort %[[LINEITEM:.*]] {
    // CHECK-NEXT: ^bb0(%[[QUANTITY:.*]]: !meld.nullable<f64>, %{{.*}}: f64,
    // CHECK-SAME: %[[SHIP:.*]]: !meld.date):
    %ordered = meld.sort %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64, %ship: !meld.date):
      // The keys are compared in turn, outermost first, and each is
      // compared the way its own direction says.
      // CHECK: meld.yield %[[SHIP]], %[[QUANTITY]]
      // CHECK-SAME: : !meld.date, !meld.nullable<f64>
      meld.yield %ship, %quantity : !meld.date, !meld.nullable<f64>
    // CHECK: } directions [asc_nulls_first, desc_nulls_last]
    } directions [asc_nulls_first, desc_nulls_last]

    // CHECK: meld.yield %[[ORDERED]]
    meld.yield %ordered
        : !meld.relation<!meld.nullable<f64>, f64, !meld.date>
  }
}

// A key may be worked out from the fields rather than be one of them, and
// each of the four directions has a spelling.
// CHECK-LABEL: meld.plan version "1.0.0"
meld.plan version "1.0.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @multiply in @arithmetic "multiply:fp64_fp64"

  meld.root names ["price", "discount"] {
    %t = meld.named_table ["t"] columns ["p", "d"]
        : !meld.relation<f64, !meld.nullable<f64>>

    // CHECK: meld.sort
    %ordered = meld.sort %t {
    ^bb0(%price: f64, %discount: !meld.nullable<f64>):
      // CHECK: %[[REVENUE:.*]] = meld.call @multiply(
      %revenue = meld.call @multiply(%price, %discount)
          : (f64, !meld.nullable<f64>) -> !meld.nullable<f64>
      // CHECK: meld.yield %[[REVENUE]] : !meld.nullable<f64>
      meld.yield %revenue : !meld.nullable<f64>
    // CHECK: } directions [desc_nulls_first]
    } directions [desc_nulls_first]

    // CHECK: meld.sort
    %again = meld.sort %ordered {
    ^bb0(%price: f64, %discount: !meld.nullable<f64>):
      meld.yield %price : f64
    // CHECK: } directions [asc_nulls_last]
    } directions [asc_nulls_last]

    meld.yield %again : !meld.relation<f64, !meld.nullable<f64>>
  }
}

// A sort over a relation with no fields takes no block arguments, and its
// keys are then whatever stands in the region on its own.
// CHECK-LABEL: meld.plan version "2.0.0"
meld.plan version "2.0.0" {
  meld.root names [] {
    %t = meld.named_table ["t"] columns [] : !meld.relation<>
    // CHECK: meld.sort %{{.*}} {
    // CHECK-NEXT: %[[THREE:.*]] = meld.literal 3 : i64
    // CHECK-NEXT: meld.yield %[[THREE]] : i64
    %ordered = meld.sort %t {
      %three = meld.literal 3 : i64
      meld.yield %three : i64
    // CHECK-NEXT: } directions [asc_nulls_last]
    } directions [asc_nulls_last]
    meld.yield %ordered : !meld.relation<>
  }
}
