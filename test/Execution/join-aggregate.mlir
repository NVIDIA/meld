// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv | FileCheck %s
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   --chunk-rows 2 --jobs 1 | FileCheck %s
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// Aggregating over a join, which is where the running totals and the
// group table meet rows that no one fragment holds. A call still folds
// every pair it runs into totals of its own and the runtime still folds
// the calls together, and what each call runs is now a product rather
// than a count — so a thread given two of the five orders runs six pairs,
// and the totals it leaves are of those six.
//
// Each order in Inputs/orders.csv matches exactly one customer, so the
// sum is of the orders:
//
//   customer 1: 200 + 500 = 700
//   customer 2: 100 + 300 = 400
//   customer 3:             450
//
// and the total of all of them is 1550. Groups come out of the table in
// whatever order the slots fell, so the sort is what makes them readable
// rather than part of what is being tested.

// CHECK: custkey: int64 not null
// CHECK: spend: double

// CHECK:      custkey:
// CHECK:      2,
// CHECK-NEXT: 3,
// CHECK-NEXT: 1

// CHECK:      spend:
// CHECK:      400,
// CHECK-NEXT: 450,
// CHECK-NEXT: 700

// The same join with nothing to group by, which is the one running total
// a call carries through its loops rather than a table it shares.
// CHECK: total: double
// CHECK: 1550

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.function @equal in @comparison "equal:i64_i64"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["custkey", "spend"] {
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_custkey", "o_totalprice"] : !meld.relation<i64, f64>
    %customer = meld.named_table ["tpch", "customer"]
        columns ["c_custkey"] : !meld.relation<i64>

    %paired = meld.cross_join %orders, %customer
        : !meld.relation<i64, f64>, !meld.relation<i64>

    %matched = meld.filter %paired {
    ^bb0(%custkey: i64, %price: f64, %key: i64):
      %same = meld.call @equal(%custkey, %key) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %grouped = meld.aggregate %matched keys {
    ^bb0(%custkey: i64, %price: f64, %key: i64):
      meld.yield %key : i64
    } measures {
    ^bb0(%custkey: i64, %price: f64, %key: i64):
      %spend = meld.measure all @sum(%price) : (f64) -> !meld.nullable<f64>
      meld.yield %spend : !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>>

    %ordered = meld.sort %grouped {
    ^bb0(%key: i64, %spend: !meld.nullable<f64>):
      meld.yield %spend : !meld.nullable<f64>
    } directions [asc_nulls_last]

    meld.yield %ordered : !meld.relation<i64, !meld.nullable<f64>>
  }

  meld.root names ["total"] {
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_custkey", "o_totalprice"] : !meld.relation<i64, f64>
    %customer = meld.named_table ["tpch", "customer"]
        columns ["c_custkey"] : !meld.relation<i64>

    %paired = meld.cross_join %orders, %customer
        : !meld.relation<i64, f64>, !meld.relation<i64>

    %matched = meld.filter %paired {
    ^bb0(%custkey: i64, %price: f64, %key: i64):
      %same = meld.call @equal(%custkey, %key) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %total = meld.aggregate %matched keys {
    ^bb0(%custkey: i64, %price: f64, %key: i64):
      meld.yield
    } measures {
    ^bb0(%custkey: i64, %price: f64, %key: i64):
      %sum = meld.measure all @sum(%price) : (f64) -> !meld.nullable<f64>
      meld.yield %sum : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>

    meld.yield %total : !meld.relation<!meld.nullable<f64>>
  }
}
