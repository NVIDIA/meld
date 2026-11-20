// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Two roots over the same rows of the same table, which is two queries as
// far as the caches are concerned: the second asks for every fragment
// column the first one asked for.
//
// Ten rows in fragments of two. A fragment that starts at row zero
// is Arrow's own buffer and is handed straight on, so it is never asked
// for here; the other four of each root have to be laid out, which is four
// copies made for the first root and four found again for the second.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 2 --jobs 1 --print-fragment-cache | FileCheck %s

// Nothing is kept, so nothing is found: every copy is made, let go of as
// soon as it is made, and made again by the root that follows.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 2 --jobs 1 --fragment-cache-bytes 0 \
// RUN:   --print-fragment-cache | FileCheck %s --check-prefix=NOTHING

// Room for three of the four copies a root makes, which for a scan come
// back to in the same order is room for none of them: by the time the
// second root asks for a fragment it is the one that went, and making it
// again evicts the next one it will ask for. A cache smaller than what a
// query comes back to answers nothing, and the rows still come out right.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 2 --jobs 1 --fragment-cache-bytes 48 \
// RUN:   --print-fragment-cache | FileCheck %s --check-prefix=TIGHT

// The answer does not depend on any of it. Both roots read the ten rows of
// Inputs/lineitem-returns.csv, in order, however the fragments they read
// them from came to be in memory.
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

// The report comes after the rows, because it is a report of running.
// CHECK: fragment columns in host memory: 4 hits, 4 misses, 0 dropped
// NOTHING: fragment columns in host memory: 0 hits, 8 misses, 8 dropped, 0 of 0 bytes held
// TIGHT: fragment columns in host memory: 0 hits, 8 misses, 5 dropped, 48 of 48 bytes held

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
