// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s

// WHERE l_extendedprice > 10000 ORDER BY l_extendedprice DESC LIMIT 3
// OFFSET 2: the third, fourth and fifth dearest of the lines kept.
//
// The eight lines over ten thousand, by price descending:
//
//   52481.37  45983.16  39620.34  25284.00  18967.20  17954.55  15964.03
//   10210.96
//
// so skipping two leaves 39620.34, 25284.00 and 18967.20.
//
// A window above an order is a window of that order, which is what makes
// this the top of the answer rather than three rows of it. Nesting the two
// the other way would ask something else — three rows, and then those in
// order — and `fetch.mlir` is where a window with nothing ordering it is.
//
// A filter runs below the sort, and below is the only place it can run: the
// rows a unit wrote are the rows there are to order, and a row the filter
// dropped was never written. Every price kept is a different one, so the
// order is total and no two runs can disagree about rows it leaves equal.

// CHECK: price: double not null

// CHECK:      price:
// CHECK:      39620.34,
// CHECK-NEXT: 25284,
// CHECK-NEXT: 18967.2
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.function @gt in @comparison "gt:fp64_fp64"

  meld.root names ["price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_extendedprice"] : !meld.relation<f64>

    %dear = meld.filter %lineitem {
    ^bb0(%price: f64):
      %floor = meld.literal 1.0e+04 : f64
      %keep = meld.call @gt(%price, %floor) : (f64, f64) -> i1
      meld.yield %keep : i1
    }

    %dearest = meld.sort %dear {
    ^bb0(%price: f64):
      meld.yield %price : f64
    } directions [desc_nulls_last]

    %page = meld.fetch %dearest offset 2 count 3 : !meld.relation<f64>

    meld.yield %page : !meld.relation<f64>
  }
}
