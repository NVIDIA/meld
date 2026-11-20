// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// Each kind, round-tripped. The result type is not written, so the round
// trip is also the check of what each kind answers with: the left's fields,
// and the right's made nullable after them for `left`, or the mark.

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["c_custkey", "o_orderkey", "o_totalprice"] {
    %customers = meld.named_table ["tpch", "customer"]
        columns ["c_custkey"] : !meld.relation<i64>
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey", "o_custkey", "o_totalprice"]
        : !meld.relation<i64, i64, !meld.nullable<f64>>

    // CHECK: %[[LEFT:.*]] = meld.join left %{{.*}}, %{{.*}} {
    // CHECK-NEXT: ^bb0(%[[CUSTKEY:.*]]: i64, %{{.*}}: i64, %[[ORDERED_BY:.*]]: i64, %{{.*}}: !meld.nullable<f64>):
    // CHECK-NEXT: %[[SAME:.*]] = meld.call @equal(%[[CUSTKEY]], %[[ORDERED_BY]])
    // CHECK-NEXT: meld.yield %[[SAME]] : i1
    // CHECK-NEXT: } : !meld.relation<i64>, !meld.relation<i64, i64, !meld.nullable<f64>>
    %left = meld.join left %customers, %orders {
    ^bb0(%custkey: i64, %orderkey: i64, %ordered_by: i64, %price: !meld.nullable<f64>):
      %same = meld.call @equal(%custkey, %ordered_by) : (i64, i64) -> i1
      meld.yield %same : i1
    } : !meld.relation<i64>, !meld.relation<i64, i64, !meld.nullable<f64>>

    %chosen = meld.project %left {
    ^bb0(%custkey: i64, %orderkey: !meld.nullable<i64>, %ordered_by: !meld.nullable<i64>,
         %price: !meld.nullable<f64>):
      meld.yield %custkey, %orderkey, %price : i64, !meld.nullable<i64>, !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<i64>, !meld.nullable<f64>>

    // CHECK: meld.yield %{{.*}} : !meld.relation<i64, !meld.nullable<i64>, !meld.nullable<f64>>
    meld.yield %chosen : !meld.relation<i64, !meld.nullable<i64>, !meld.nullable<f64>>
  }

  meld.root names ["c_custkey"] {
    %customers = meld.named_table ["tpch", "customer"]
        columns ["c_custkey"] : !meld.relation<i64>
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_custkey"] : !meld.relation<i64>

    // CHECK: %[[SEMI:.*]] = meld.join left_semi
    %ordered = meld.join left_semi %customers, %orders {
    ^bb0(%custkey: i64, %ordered_by: i64):
      %same = meld.call @equal(%custkey, %ordered_by) : (i64, i64) -> i1
      meld.yield %same : i1
    } : !meld.relation<i64>, !meld.relation<i64>

    %returns = meld.named_table ["tpch", "orders"]
        columns ["o_custkey"] : !meld.relation<i64>

    // CHECK: %[[ANTI:.*]] = meld.join left_anti %[[SEMI]]
    %never = meld.join left_anti %ordered, %returns {
    ^bb0(%custkey: i64, %ordered_by: i64):
      %same = meld.call @equal(%custkey, %ordered_by) : (i64, i64) -> i1
      meld.yield %same : i1
    } : !meld.relation<i64>, !meld.relation<i64>

    // CHECK: meld.yield %[[ANTI]] : !meld.relation<i64>
    meld.yield %never : !meld.relation<i64>
  }

  meld.root names ["c_custkey", "ordered"] {
    %customers = meld.named_table ["tpch", "customer"]
        columns ["c_custkey"] : !meld.relation<!meld.nullable<i64>>
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_custkey"] : !meld.relation<i64>

    // CHECK: %[[MARK:.*]] = meld.join left_mark
    // CHECK: meld.yield %{{.*}} : !meld.nullable<i1>
    %marked = meld.join left_mark %customers, %orders {
    ^bb0(%custkey: !meld.nullable<i64>, %ordered_by: i64):
      %same = meld.call @equal(%custkey, %ordered_by)
          : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %same : !meld.nullable<i1>
    } : !meld.relation<!meld.nullable<i64>>, !meld.relation<i64>

    // CHECK: meld.yield %[[MARK]] : !meld.relation<!meld.nullable<i64>, !meld.nullable<i1>>
    meld.yield %marked : !meld.relation<!meld.nullable<i64>, !meld.nullable<i1>>
  }
}
