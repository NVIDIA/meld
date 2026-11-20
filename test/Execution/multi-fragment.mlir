// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// One thread and a fragment per row: ten fragments, and one call of the
// unit over all of them.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 1 --jobs 1 | FileCheck %s

// Ten fragments over three threads, so a call still covers several of them
// but no longer all.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 1 --jobs 3 | FileCheck %s

// More threads asked for than there are fragments to give them. There is no
// work in a call of no fragments, so the threads that would get one are not
// asked to run.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 4 --jobs 8 | FileCheck %s

// And the whole table as one fragment, which is what no splitting means.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s

// A projection over the ten rows of Inputs/lineitem-returns.csv, which
// keeps every one of them. What is being tested is that a call of the unit
// over several fragments answers with the rows of all of them, in order.
//
// A unit writes its rows from the front of the buffer it was given, and
// where it is up to is what its loops carry. So this is the check that the
// fragment loop carries it too: a fragment that started again at the front
// would write over the rows of the one before it, and ten fragments down one
// thread would answer with one row rather than ten.
//
// The order is part of the answer here for the same reason. A call lays its
// fragments down in the order it was handed them and the runtime lays the
// calls down in the order it made them, so reading the column top to bottom
// is reading the table top to bottom, however it was split.
//
// The rows are checked in order but not as one run of lines, because each
// call answers with a piece of the column and how many pieces there are is
// how many calls there were — which is the one thing here that does depend
// on how the input was split.

// CHECK: price: double not null
// CHECK: 100
// CHECK: 200
// CHECK: 50
// CHECK: 70
// CHECK: 30
// CHECK: 10
// CHECK: 5
// CHECK: 20
// CHECK: 40
// CHECK: 60

meld.plan version "0.99.0" {
  meld.root names ["price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_extendedprice"] : !meld.relation<f64>

    %price = meld.project %lineitem {
    ^bb0(%price: f64):
      meld.yield %price : f64
    } : !meld.relation<f64>

    meld.yield %price : !meld.relation<f64>
  }
}
