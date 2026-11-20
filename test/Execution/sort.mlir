// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s

// ORDER BY l_discount ASC NULLS LAST, l_quantity DESC NULLS FIRST.
//
// The two keys want NULL at opposite ends, which is the case worth having:
// Arrow is given one null placement for a whole sort, and SQL gives every
// key its own. The ten rows of `lineitem.csv`, by discount then quantity:
//
//   discount  quantity  price
//       0.04        13  15964.03
//       0.05         8  10210.96
//       0.05         2   2618.42
//       0.06      NULL  18967.20   <- NULLS FIRST, within its discount
//       0.06        24  25284.00
//       0.06        17  17954.55
//       0.07        41  52481.37
//       0.07        28  39620.34
//       0.09        36  45983.16
//       NULL         5   6829.05   <- NULLS LAST, over the whole answer
//
// A missing quantity is first among the rows it shares a discount with and
// nowhere else, and a missing discount is last of all: where one key puts
// NULL says nothing about where another does.
//
// Each run expects the same rows in the same order, down to a chunk of one
// row. Ordering happens once every chunk is in, so how the input was split
// decides nothing — and no two rows here are equal under both keys, so the
// order is total and there is nothing left for chunking to decide. Gathering
// the rows in order leaves one chunk however many it read, which is why the
// answer prints as a single list below and `fetch.mlir` cannot expect that.

// CHECK: discount: double
// CHECK: quantity: double
// CHECK: price: double not null

// CHECK:      discount:
// CHECK:      0.04,
// CHECK-NEXT: 0.05,
// CHECK-NEXT: 0.05,
// CHECK-NEXT: 0.06,
// CHECK-NEXT: 0.06,
// CHECK-NEXT: 0.06,
// CHECK-NEXT: 0.07,
// CHECK-NEXT: 0.07,
// CHECK-NEXT: 0.09,
// CHECK-NEXT: null

// CHECK:      quantity:
// CHECK:      13,
// CHECK-NEXT: 8,
// CHECK-NEXT: 2,
// CHECK-NEXT: null,
// CHECK-NEXT: 24,
// CHECK-NEXT: 17,
// CHECK-NEXT: 41,
// CHECK-NEXT: 28,
// CHECK-NEXT: 36,
// CHECK-NEXT: 5

// The column no key mentions comes along with the row it belongs to: a sort
// rearranges rows and not columns.
// CHECK:      price:
// CHECK:      15964.03,
// CHECK-NEXT: 10210.96,
// CHECK-NEXT: 2618.42,
// CHECK-NEXT: 18967.2,
// CHECK-NEXT: 25284,
// CHECK-NEXT: 17954.55,
// CHECK-NEXT: 52481.37,
// CHECK-NEXT: 39620.34,
// CHECK-NEXT: 45983.16,
// CHECK-NEXT: 6829.05
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.root names ["discount", "quantity", "price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_discount", "l_quantity", "l_extendedprice"]
        : !meld.relation<!meld.nullable<f64>, !meld.nullable<f64>, f64>

    %ordered = meld.sort %lineitem {
    ^bb0(%discount: !meld.nullable<f64>, %quantity: !meld.nullable<f64>,
         %price: f64):
      meld.yield %discount, %quantity
          : !meld.nullable<f64>, !meld.nullable<f64>
    } directions [asc_nulls_last, desc_nulls_first]

    meld.yield %ordered
        : !meld.relation<!meld.nullable<f64>, !meld.nullable<f64>, f64>
  }
}
