// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s

// A page past the end of the answer is empty, and that is a window like any
// other rather than a mistake: the ten rows are skipped by the offset and
// there is nothing left for the count to keep. The answer still has its
// columns, because what a plan answers with is its schema and not its rows.

// CHECK: quantity: double
// CHECK-NOT: {{[0-9]}}

meld.plan version "0.99.0" {
  meld.root names ["quantity"] {
    %lineitem = meld.named_table ["tpch", "lineitem"] columns ["l_quantity"]
        : !meld.relation<!meld.nullable<f64>>

    %beyond = meld.fetch %lineitem offset 99 count 10
        : !meld.relation<!meld.nullable<f64>>

    meld.yield %beyond : !meld.relation<!meld.nullable<f64>>
  }
}
