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

// An inner join, which is not its own thing here: a pairing of everything
// with everything, and a filter above it keeping the pairs that agree. The
// filter is the one that has always been there, reading its row of the
// pairing exactly as it reads a row of a scan, which is why there is
// nothing in the join for a condition to live in.
//
// Fifteen pairs reach the filter and five come out, one per order, because
// every order in Inputs/orders.csv names a customer in
// Inputs/customer.csv and no two customers share a key. The balances are
// the join doing its work: the order of customer 2 pairs with 22, not
// with the balance that sat beside it in the file.

// CHECK: orderkey: int64 not null
// CHECK: balance: double not null

// CHECK: orderkey:
// CHECK: 1
// CHECK: 2
// CHECK: 3
// CHECK: 4
// CHECK: 5

// CHECK: balance:
// CHECK: 22
// CHECK: 11
// CHECK: 22
// CHECK: 33
// CHECK: 11

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["orderkey", "balance"] {
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey", "o_custkey"] : !meld.relation<i64, i64>
    %customer = meld.named_table ["tpch", "customer"]
        columns ["c_custkey", "c_acctbal"] : !meld.relation<i64, f64>

    %paired = meld.cross_join %orders, %customer
        : !meld.relation<i64, i64>, !meld.relation<i64, f64>

    %matched = meld.filter %paired {
    ^bb0(%orderkey: i64, %custkey: i64, %key: i64, %balance: f64):
      %same = meld.call @equal(%custkey, %key) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %answer = meld.project %matched {
    ^bb0(%orderkey: i64, %custkey: i64, %key: i64, %balance: f64):
      meld.yield %orderkey, %balance : i64, f64
    } : !meld.relation<i64, f64>

    meld.yield %answer : !meld.relation<i64, f64>
  }
}
