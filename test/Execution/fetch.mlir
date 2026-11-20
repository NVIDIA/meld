// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s

// OFFSET and LIMIT with nothing ordering the rows, which is a question
// about the order they arrived in. Here that is the order the file has
// them, and it survives chunking: a row passes through a unit one for one,
// so each call writes the rows of its fragments in order and the calls are
// answered in order. A plan whose rows are filtered on a GPU has no such
// order to take a window of, which is why nothing here runs there.
//
// `lineitem.csv` as it stands, ten rows, quantity and price:
//
//   17  36  8  28  24  NULL  5  13  41  2
//
// `offset 7 count all` is OFFSET 7: the last three rows, 13, 41 and 2. The
// fetch above it then asks for five of the two it is left, and five rows
// are not there to be had — a count is the most a fetch keeps and not a
// number of rows it promises.

// A window keeps the pieces it took the rows from, and a piece is what one
// call of the unit answered with, so how many lists the answer prints in is
// how many calls there were. The checks below ask for the rows and their
// order, which is what the plan asked about.

// CHECK: quantity: double
// CHECK: price: double not null

// CHECK:     quantity:
// CHECK:     41
// CHECK:     2
// CHECK:     price:
// CHECK:     52481.37
// CHECK:     2618.42

meld.plan version "0.99.0" {
  meld.root names ["quantity", "price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice"]
        : !meld.relation<!meld.nullable<f64>, f64>

    %last = meld.fetch %lineitem offset 7 count all
        : !meld.relation<!meld.nullable<f64>, f64>
    %tail = meld.fetch %last offset 1 count 5
        : !meld.relation<!meld.nullable<f64>, f64>

    meld.yield %tail : !meld.relation<!meld.nullable<f64>, f64>
  }
}
