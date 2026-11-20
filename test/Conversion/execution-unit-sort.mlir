// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// An ordered root compiles to the unit it would have without the order. A
// sort is a pipeline breaker: it needs every row before it can place any
// one of them, and a unit sees only the fragments it was handed. So the
// ordering is left for the runtime, which has the whole answer to order,
// and what the unit is asked for is the rows — the same loops, the same
// filter, the same store as the plan beneath the sort compiles to on its
// own.

// CHECK-LABEL: func.func @meld_unit_0

// The fragments and the rows of one of them, and nothing the sort added.
// CHECK-COUNT-2: scf.for
// CHECK-NOT: scf.for

// CHECK: scf.if
// CHECK: llvm.store
// CHECK: return

// Nothing of the order is left behind for anything to lower, because
// nothing here lowers it: the runtime reads the ordering off the plan
// before the plan is compiled away.
// CHECK-NOT: meld.sort
// CHECK-NOT: meld.fetch

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.function @lt in @comparison "lt:fp64_fp64"

  meld.root names ["quantity"] {
    %lineitem = meld.named_table ["tpch", "lineitem"] columns ["l_quantity"]
        : !meld.relation<f64>

    %small = meld.filter %lineitem {
    ^bb0(%quantity: f64):
      %limit = meld.literal 24.0 : f64
      %keep = meld.call @lt(%quantity, %limit) : (f64, f64) -> i1
      meld.yield %keep : i1
    }

    %ordered = meld.sort %small {
    ^bb0(%quantity: f64):
      meld.yield %quantity : f64
    } directions [desc_nulls_first]

    %top = meld.fetch %ordered offset 0 count 2 : !meld.relation<f64>

    meld.yield %top : !meld.relation<f64>
  }
}
