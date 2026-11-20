// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv | FileCheck %s

// The table a join reads second is handed over whole however the first is
// split, so neither splitting the first nor spreading it over threads
// changes the pairs or the order they come in.
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   --chunk-rows 2 --jobs 1 | FileCheck %s
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// The second table split as well, which is the loop inside the row loop
// running over more than one fragment.
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   --chunk-rows 1 --jobs 2 | FileCheck %s

// Every pairing of the five rows of Inputs/orders.csv with the three of
// Inputs/customer.csv: fifteen rows, each order's row against all three
// customers before the next order's. That order is the loop nest read out
// loud — the left table outside, the right table inside — and it is what
// says the pairing is nested loops and not something that happened to
// count to fifteen.

// CHECK: orderkey: int64 not null
// CHECK: balance: double not null

// CHECK: orderkey:
// CHECK: 1
// CHECK: 1
// CHECK: 1
// CHECK: 2
// CHECK: 2
// CHECK: 2
// CHECK: 3
// CHECK: 3
// CHECK: 3
// CHECK: 4
// CHECK: 4
// CHECK: 4
// CHECK: 5
// CHECK: 5
// CHECK: 5

// CHECK: balance:
// CHECK: 11
// CHECK: 22
// CHECK: 33
// CHECK: 11
// CHECK: 22
// CHECK: 33
// CHECK: 11
// CHECK: 22
// CHECK: 33
// CHECK: 11
// CHECK: 22
// CHECK: 33
// CHECK: 11
// CHECK: 22
// CHECK: 33

meld.plan version "0.99.0" {
  meld.root names ["orderkey", "balance"] {
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey"] : !meld.relation<i64>
    %customer = meld.named_table ["tpch", "customer"]
        columns ["c_acctbal"] : !meld.relation<f64>

    %paired = meld.cross_join %orders, %customer
        : !meld.relation<i64>, !meld.relation<f64>

    meld.yield %paired : !meld.relation<i64, f64>
  }
}
