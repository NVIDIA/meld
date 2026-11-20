// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// The pairing itself: two scans and every pair of their rows. The result
// type is not written, so the round trip is also the check that it comes
// back as the left's fields followed by the right's.

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.root names ["o_orderkey", "o_custkey", "c_custkey", "c_acctbal"] {
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey", "o_custkey"] : !meld.relation<i64, i64>
    %customers = meld.named_table ["tpch", "customer"]
        columns ["c_custkey", "c_acctbal"]
        : !meld.relation<i64, !meld.nullable<f64>>

    // CHECK: %[[PAIRS:.*]] = meld.cross_join %{{.*}}, %{{.*}} : !meld.relation<i64, i64>, !meld.relation<i64, !meld.nullable<f64>>
    %pairs = meld.cross_join %orders, %customers
        : !meld.relation<i64, i64>, !meld.relation<i64, !meld.nullable<f64>>

    // CHECK-NEXT: meld.yield %[[PAIRS]] : !meld.relation<i64, i64, i64, !meld.nullable<f64>>
    meld.yield %pairs : !meld.relation<i64, i64, i64, !meld.nullable<f64>>
  }
}

// An inner join is the pairing with the condition tested above it, which is
// how a `JoinRel` of the inner type arrives. The filter's block takes the
// pair's fields, so the condition reads one side's key beside the other's.
// CHECK-LABEL: meld.plan version "1.0.0"
meld.plan version "1.0.0" {
  meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["o_orderkey", "c_acctbal"] {
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey", "o_custkey"] : !meld.relation<i64, i64>
    %customers = meld.named_table ["tpch", "customer"]
        columns ["c_custkey", "c_acctbal"]
        : !meld.relation<i64, !meld.nullable<f64>>
    %pairs = meld.cross_join %orders, %customers
        : !meld.relation<i64, i64>, !meld.relation<i64, !meld.nullable<f64>>

    // CHECK: meld.filter %{{.*}} {
    // CHECK-NEXT: ^bb0(%{{.*}}: i64, %[[CUSTKEY:.*]]: i64, %[[KEY:.*]]: i64, %{{.*}}: !meld.nullable<f64>):
    // CHECK-NEXT: meld.call @equal(%[[CUSTKEY]], %[[KEY]])
    %matched = meld.filter %pairs {
    ^bb0(%orderkey: i64, %custkey: i64, %key: i64,
         %acctbal: !meld.nullable<f64>):
      %same = meld.call @equal(%custkey, %key) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %chosen = meld.project %matched {
    ^bb0(%orderkey: i64, %custkey: i64, %key: i64,
         %acctbal: !meld.nullable<f64>):
      meld.yield %orderkey, %acctbal : i64, !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>>

    meld.yield %chosen : !meld.relation<i64, !meld.nullable<f64>>
  }
}

// A relation with no fields pairs too: the result is the other side's
// fields, and a row of it for every row the pairing met.
// CHECK-LABEL: meld.plan version "2.0.0"
meld.plan version "2.0.0" {
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
    %u = meld.named_table ["u"] columns ["b"] : !meld.relation<i64>
    %none = meld.project %u {
    ^bb0(%b: i64):
      meld.yield
    } : !meld.relation<>

    // CHECK: %[[PAIRS:.*]] = meld.cross_join %{{.*}}, %{{.*}} : !meld.relation<i32>, !meld.relation<>
    %pairs = meld.cross_join %t, %none
        : !meld.relation<i32>, !meld.relation<>
    // CHECK-NEXT: meld.yield %[[PAIRS]] : !meld.relation<i32>
    meld.yield %pairs : !meld.relation<i32>
  }
}
