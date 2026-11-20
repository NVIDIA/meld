// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --print-inputs | FileCheck %s

// The plan states the type of every column it reads, so the CSV supplies
// values and nothing else: the reader is told what to parse them as, and an
// empty field is the NULL a nullable column admits.

// CHECK: tpch.lineitem = l_quantity: double
// CHECK-NEXT: l_extendedprice: double not null
// CHECK-NEXT: l_discount: double
// CHECK-NEXT: l_shipdate: date32[day] not null

meld.plan version "0.99.0" {
  meld.root names ["l_quantity", "l_extendedprice", "l_discount",
                   "l_shipdate"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"]
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>,
                         !meld.date>
    meld.yield %lineitem
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>,
                         !meld.date>
  }
}

// The values arrive as the plan's types, NULLs included.
// CHECK: l_quantity:
// CHECK: 17,
// CHECK: null,
// CHECK: l_discount:
// CHECK: null,
