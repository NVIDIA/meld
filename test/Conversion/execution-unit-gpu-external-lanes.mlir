// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit="target=gpu lanes=external" | FileCheck %s

// The same root as execution-unit-gpu.mlir, compiled with lanes=external.
// This is for a unit that is called as a function from inside another kernel:
// the code calling the unit defines meld_thread_rows.

// The module declares meld_thread_rows and does not define it.
// CHECK: func.func private @meld_thread_rows(i64, i64) -> (i64, i64){{$}}

// No function in the module reads the thread, block or grid indices.
// CHECK-NOT: nvvm.read.ptx.sreg

// The unit still calls meld_thread_rows once and uses the result as the
// bounds of its row loop.
// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%[[START:[^:]*]]: i64, %[[STRIDE:[^:]*]]: i64,
// CHECK: %[[RANGE:.*]]:2 = call @meld_thread_rows(%[[START]], %[[STRIDE]])
// CHECK-DAG: %[[LOWER:.*]] = arith.index_cast %[[RANGE]]#0
// CHECK-DAG: %[[STEP:.*]] = arith.index_cast %[[RANGE]]#1
// CHECK: scf.for %{{.*}} = %[[LOWER]] to %{{.*}} step %[[STEP]] {
// CHECK-NOT: nvvm.read.ptx.sreg

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i64>
    %p = meld.project %t {
    ^bb0(%x: i64):
      meld.yield %x : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}
