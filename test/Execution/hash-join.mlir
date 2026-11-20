// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv | FileCheck %s

// The build side in several fragments, so that a row is found by which
// fragment it is in as well as where it sits in one.
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   --chunk-rows 2 --jobs 1 | FileCheck %s
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// The table built before the run, which reads it rather than its own.
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   --build-joins-first --chunk-rows 1 --jobs 4 | FileCheck %s

// One to many, which is what a join's table is shaped for: an order
// reaches a run of lines rather than one, and a run is any length.
//
//   order  lines
//       1  10 20
//       2  5
//       3  —
//       4  7 8 9
//       5  —
//
// Six rows out of thirty-five possible pairs. The line of order 7 is a
// row of the build side no order reaches, and orders 3 and 5 reach no
// line.
//
// The pairs of one order come back in the order the lines were read, a
// bucket being filled in as the build side is walked.

// CHECK: orderkey: int64 not null
// CHECK: quantity: int64 not null

// CHECK: orderkey:
// CHECK: 1
// CHECK: 1
// CHECK: 2
// CHECK: 4
// CHECK: 4
// CHECK: 4

// CHECK: quantity:
// CHECK: 10
// CHECK: 20
// CHECK: 5
// CHECK: 7
// CHECK: 8
// CHECK: 9

// And no more than those, the values above being in order but not
// necessarily all of them: six rows in two columns is twelve values.
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=PAIRS
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   --chunk-rows 1 --jobs 4 \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=PAIRS

// PAIRS: 12

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["orderkey", "quantity"] {
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey"] : !meld.relation<i64>
    %lines = meld.named_table ["tpch", "orderlines"]
        columns ["l_orderkey", "l_quantity"] : !meld.relation<i64, i64>

    %paired = meld.cross_join %orders, %lines
        : !meld.relation<i64>, !meld.relation<i64, i64>

    %matched = meld.filter %paired {
    ^bb0(%orderkey: i64, %key: i64, %quantity: i64):
      %same = meld.call @equal(%orderkey, %key) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %answer = meld.project %matched {
    ^bb0(%orderkey: i64, %key: i64, %quantity: i64):
      meld.yield %orderkey, %quantity : i64, i64
    } : !meld.relation<i64, i64>

    meld.yield %answer : !meld.relation<i64, i64>
  }
}
