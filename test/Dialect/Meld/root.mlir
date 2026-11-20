// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// A scan of TPC-H's lineitem, rooted under the names Q6 reads it by. The scan
// is logical: no connector, no split, no device.

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  // CHECK-NEXT: meld.root names ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"]
  meld.root names ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"] {
    // CHECK-NEXT: %[[LINEITEM:.*]] = meld.named_table ["tpch", "lineitem"]
    // CHECK-SAME: columns ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"]
    // CHECK-SAME: : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>, !meld.date>
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"]
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>,
                         !meld.date>
    // CHECK-NEXT: meld.yield %[[LINEITEM]]
    meld.yield %lineitem
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>,
                         !meld.date>
  }
}

// A table name has as many parts as the catalog needs, including just one.
// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  // CHECK-NEXT: meld.root names ["x"]
  meld.root names ["x"] {
    // CHECK-NEXT: meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// A plan may have more than one root.
// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  // CHECK: meld.root names ["x"]
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
  // CHECK: meld.root names ["y"]
  meld.root names ["y"] {
    %u = meld.named_table ["u"] columns ["y"] : !meld.relation<f64>
    meld.yield %u : !meld.relation<f64>
  }
}
