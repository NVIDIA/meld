// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.root names ["price", "reading", "flag"] {
    %t = meld.named_table ["t"] columns ["price", "reading", "flag"]
        : !meld.relation<i64, !meld.nullable<f64>, i1>

    %converted = meld.project %t {
    ^bb0(%price: i64, %reading: !meld.nullable<f64>, %flag: i1):
      // A conversion that cannot fail still says what a failure would do.
      // CHECK: meld.cast %{{.*}} : i64 to f64 failure error
      %widened = meld.cast %price : i64 to f64 failure error

      // Narrowing can fail, and the NULL it returns needs a nullable result.
      // CHECK: meld.cast %{{.*}} : !meld.nullable<f64> to !meld.nullable<i64>
      // CHECK-SAME: failure return_null
      %rounded = meld.cast %reading
          : !meld.nullable<f64> to !meld.nullable<i64> failure return_null

      // Widening a value to admit NULL is a cast like any other.
      // CHECK: meld.cast %{{.*}} : i1 to !meld.nullable<i1> failure error
      %maybe = meld.cast %flag : i1 to !meld.nullable<i1> failure error

      meld.yield %widened, %rounded, %maybe
          : f64, !meld.nullable<i64>, !meld.nullable<i1>
    } : !meld.relation<f64, !meld.nullable<i64>, !meld.nullable<i1>>

    meld.yield %converted
        : !meld.relation<f64, !meld.nullable<i64>, !meld.nullable<i1>>
  }
}

// Temporal types are cast like the rest.
// CHECK-LABEL: meld.plan version "1.0.0"
meld.plan version "1.0.0" {
  meld.root names ["at"] {
    %t = meld.named_table ["t"] columns ["at"]
        : !meld.relation<!meld.timestamp<ns>>
    %days = meld.project %t {
    ^bb0(%at: !meld.timestamp<ns>):
      // CHECK: meld.cast %{{.*}} : !meld.timestamp<ns> to !meld.timestamp<us>
      // CHECK-SAME: failure error
      %coarse = meld.cast %at
          : !meld.timestamp<ns> to !meld.timestamp<us> failure error
      // CHECK: meld.cast %{{.*}} : !meld.timestamp<us> to !meld.date
      %day = meld.cast %coarse : !meld.timestamp<us> to !meld.date failure error
      meld.yield %day : !meld.date
    } : !meld.relation<!meld.date>
    meld.yield %days : !meld.relation<!meld.date>
  }
}
