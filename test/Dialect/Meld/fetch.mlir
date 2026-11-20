// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.root names ["l_quantity", "l_extendedprice"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice"]
        : !meld.relation<!meld.nullable<f64>, f64>

    %ordered = meld.sort %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64):
      meld.yield %price : f64
    } directions [desc_nulls_last]

    // SQL's OFFSET 10 LIMIT 10: the second page of ten.
    // CHECK: %[[PAGE:.*]] = meld.fetch %{{.*}} offset 10 count 10
    // CHECK-SAME: : !meld.relation<!meld.nullable<f64>, f64>
    %page = meld.fetch %ordered offset 10 count 10
        : !meld.relation<!meld.nullable<f64>, f64>

    // CHECK: meld.yield %[[PAGE]]
    meld.yield %page : !meld.relation<!meld.nullable<f64>, f64>
  }
}

// LIMIT with no OFFSET skips no rows, and OFFSET with no LIMIT keeps every
// row after the ones it skipped, which is the count Substrait writes as -1.
// CHECK-LABEL: meld.plan version "1.0.0"
meld.plan version "1.0.0" {
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["a"] : !meld.relation<i64>

    // CHECK: meld.fetch %{{.*}} offset 0 count 5 : !meld.relation<i64>
    %first = meld.fetch %t offset 0 count 5 : !meld.relation<i64>

    // CHECK: meld.fetch %{{.*}} offset 2 count all : !meld.relation<i64>
    %rest = meld.fetch %first offset 2 count all : !meld.relation<i64>

    // A count of no rows is a count like any other, and answers with
    // nothing.
    // CHECK: meld.fetch %{{.*}} offset 0 count 0 : !meld.relation<i64>
    %none = meld.fetch %rest offset 0 count 0 : !meld.relation<i64>

    meld.yield %none : !meld.relation<i64>
  }
}
