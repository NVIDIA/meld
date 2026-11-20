// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit=group-table=open-addressing | FileCheck %s
// RUN: meld-opt %s --meld-to-execution-unit=group-table=sorted \
// RUN:   --verify-diagnostics

// Which kind of table a grouped unit keeps its running totals in is asked
// for by name, and the name reaches a registered kind or the plan does not
// lower. Only Meld's own open-addressing table is registered here; a kind added from
// outside answers to its own name the same way.
//
// Whoever runs the units is told the same name, so that the table it puts
// in the output buffers is the one the unit was built to look for. See
// `Conversion/GroupTableKind.h` and `Execution/GroupTableStorage.h`.

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  // CHECK-LABEL: func.func @meld_unit_0
  meld.root names ["key", "total"] {
    %t = meld.named_table ["t"] columns ["k", "v"] : !meld.relation<i64, f64>
    // expected-error@+1 {{no group table of kind 'sorted'}}
    %summary = meld.aggregate %t keys {
    ^bb0(%k: i64, %v: f64):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %v: f64):
      %total = meld.measure all @sum(%v) : (f64) -> !meld.nullable<f64>
      meld.yield %total : !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>>
    meld.yield %summary : !meld.relation<i64, !meld.nullable<f64>>
  }
}

// The hash table's own call, which is the whole of what a unit asks of a
// table: the keys it was handed a row at a time, and a slot back.
// CHECK: llvm.call @meld_group_slot
