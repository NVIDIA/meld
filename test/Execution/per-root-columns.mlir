// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Three roots over the one table, each reading it its own way: one column,
// a different column, and both of them in the order neither the file nor
// the other roots put them in.
//
// A table is bound once per name however many roots read it, so what is
// bound covers all of them — and each root has to be handed what it was
// compiled to read. A unit reads its columns by position, so a root given
// the columns of another, or the right columns in another order, answers
// with the wrong values rather than with an error.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --jobs 1 | FileCheck %s

// The same with the table fragmented, which is where the caches
// see it. Two roots read l_extendedprice and hold it in different
// positions, so a cache that answered by position rather than by the
// buffer asked for would cross them.
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 1 | FileCheck %s

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// The ten rows of Inputs/lineitem-returns.csv. l_quantity is the column
// with the NULL in it and l_extendedprice is ten times it, which is what
// makes a crossed pair of columns show up as a wrong answer here.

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

// CHECK: quantity: double
// CHECK: 10
// CHECK: 20
// CHECK: 5
// CHECK: 7
// CHECK: null
// CHECK: 3
// CHECK: 1
// CHECK: 2
// CHECK: 4
// CHECK: 6

// CHECK: quantity: double
// CHECK: price: double not null
// CHECK: quantity:
// CHECK: 10
// CHECK: 20
// CHECK: 5
// CHECK: 7
// CHECK: null
// CHECK: 3
// CHECK: 1
// CHECK: 2
// CHECK: 4
// CHECK: 6
// CHECK: price:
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
    meld.yield %lineitem : !meld.relation<f64>
  }

  // A column the root before it does not read at all, so the table bound
  // for the two of them holds more than either one reads.
  meld.root names ["quantity"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity"] : !meld.relation<!meld.nullable<f64>>
    meld.yield %lineitem : !meld.relation<!meld.nullable<f64>>
  }

  // Both columns, in the order the other two roots asked for them and the
  // file holds them backwards.
  meld.root names ["quantity", "price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice"]
        : !meld.relation<!meld.nullable<f64>, f64>
    meld.yield %lineitem : !meld.relation<!meld.nullable<f64>, f64>
  }
}
