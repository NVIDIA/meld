// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A plan's result is Arrow, and Arrow is what a plan reads, so one plan's
// output is another's input with nothing in between. That is what makes it
// possible to hand the buffers of one execution unit to the next.

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   -o %t.arrow
// RUN: meld-run %S/filter-project.mlir --table tpch.lineitem=%t.arrow \
// RUN:   | FileCheck %s

// CHECK: revenue: double
// CHECK: 1077.273
// CHECK: 510.548
// CHECK: 130.921

meld.plan version "0.99.0" {
  meld.root names ["l_quantity", "l_extendedprice", "l_discount"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount"]
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>>
    meld.yield %lineitem
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>>
  }
}
