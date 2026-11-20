// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: not meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv 2>&1 \
// RUN:   | FileCheck %s

// A sort key has to be a field of the rows being ordered. The key here is
// worked out from two of them, and nothing can work it out by the time the
// sort runs: the rows were written out by a unit that is over, and all the
// ordering has is columns. ORDER BY l_extendedprice * l_quantity is asked
// instead by projecting that product below the sort and ordering by it.

// CHECK: error: no ordering by a key that is not a field of the rows ordered
// CHECK-SAME: a sort is a pipeline breaker
// CHECK-SAME: belongs below the sort

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @multiply in @arithmetic "multiply:fp64_fp64"

  meld.root names ["quantity", "price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice"]
        : !meld.relation<!meld.nullable<f64>, f64>

    %ordered = meld.sort %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64):
      %total = meld.call @multiply(%price, %quantity)
          : (f64, !meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %total : !meld.nullable<f64>
    } directions [desc_nulls_last]

    meld.yield %ordered : !meld.relation<!meld.nullable<f64>, f64>
  }
}
