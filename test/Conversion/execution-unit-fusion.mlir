// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// TPC-H Q6's shape, without its date predicates: two filters and a
// projection over one scan. The point of the check is that there is one
// loop over rows and one store, and that the multiplication happens inside
// the filters rather than on rows they drop.

// CHECK-LABEL: func.func @meld_unit_0

// Two loops and no more: the fragments the call was handed, and the rows of
// whichever one it has reached. Both filters and the projection are stages
// of that inner loop rather than passes of their own, which is the whole of
// what fusing them means.
// CHECK-COUNT-2: scf.for
// CHECK-NOT: scf.for

// CHECK: scf.if
// CHECK: scf.if
// CHECK: arith.mulf
// CHECK: llvm.store
// CHECK-NOT: llvm.store {{.*}} f64

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @between in @comparison "between:fp64_fp64_fp64"
  meld.function @multiply in @arithmetic "multiply:fp64_fp64"

  meld.root names ["revenue"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount"]
        : !meld.relation<f64, f64, f64>

    %small = meld.filter %lineitem {
    ^bb0(%quantity: f64, %price: f64, %discount: f64):
      %limit = meld.literal 24.0 : f64
      %keep = meld.call @lt(%quantity, %limit) : (f64, f64) -> i1
      meld.yield %keep : i1
    }

    %discounted = meld.filter %small {
    ^bb0(%quantity: f64, %price: f64, %discount: f64):
      %low = meld.literal 0.05 : f64
      %high = meld.literal 0.07 : f64
      %keep = meld.call @between(%discount, %low, %high)
          : (f64, f64, f64) -> i1
      meld.yield %keep : i1
    }

    %revenue = meld.project %discounted {
    ^bb0(%quantity: f64, %price: f64, %discount: f64):
      %amount = meld.call @multiply(%price, %discount) : (f64, f64) -> f64
      meld.yield %amount : f64
    } : !meld.relation<f64>

    meld.yield %revenue : !meld.relation<f64>
  }
}
