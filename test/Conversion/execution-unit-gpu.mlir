// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit=target=gpu | FileCheck %s

// The same root as execution-unit.mlir, compiled for a GPU. The loop body is
// the same code; what differs is which rows a thread runs and how it claims
// the row it writes.

// Reading and writing a column are the same functions a CPU unit calls: the
// buffers are laid out the same way whoever is walking them.
// CHECK-LABEL: func.func private @meld_store_field_i64

// Claiming a row and counting it are the same act, which is a function of
// its own like the rest of what a unit does to a buffer.
// CHECK-LABEL: func.func private @meld_claim_row
// CHECK: %[[CLAIMED:.*]] = llvm.atomicrmw add %{{.*}}, %{{.*}} monotonic
// CHECK: arith.index_cast %[[CLAIMED]] : i64 to index

// CHECK-LABEL: func.func private @meld_load_payload_i64

// A lane is told where in the grid it is rather than which rows to run, and
// works the rest out: it starts at its own index past `start` and steps by
// `stride` lanes at a time.
// CHECK-LABEL: func.func private @meld_thread_rows
// CHECK-SAME: (%[[START:[^:]*]]: i64, %[[STRIDE:[^:]*]]: i64) -> (i64, i64)
// CHECK-DAG: nvvm.read.ptx.sreg.tid.x
// CHECK-DAG: nvvm.read.ptx.sreg.ctaid.x
// CHECK-DAG: nvvm.read.ptx.sreg.ntid.x
// CHECK-DAG: nvvm.read.ptx.sreg.nctaid.x
// CHECK: %[[FIRST:.*]] = arith.addi %[[START]], %{{.*}} : i64
// CHECK: %[[STEP64:.*]] = arith.muli %[[STRIDE]], %{{.*}} : i64
// CHECK: return %[[FIRST]], %[[STEP64]]

// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%[[START:[^:]*]]: i64, %[[STRIDE:[^:]*]]: i64, %[[FRAGMENTS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[IN:[^:]*]]: !llvm.ptr, %[[IN_ROWS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[OUT:[^:]*]]: !llvm.ptr, %[[WRITTEN:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr)

// What the unit was told, as the lane running it has to read it. Asked once,
// above the fragments: where in the grid a lane is does not depend on which
// of them it is reading.
// CHECK: %[[RANGE:.*]]:2 = call @meld_thread_rows(%[[START]], %[[STRIDE]])

// CHECK-DAG: %[[LOWER:.*]] = arith.index_cast %[[RANGE]]#0
// CHECK-DAG: %[[STEP:.*]] = arith.index_cast %[[RANGE]]#1

// How many fragments the loop walks is read out of the counts the unit
// was handed, one per input it reads.
// CHECK: %[[AT_COUNT:.*]] = llvm.getelementptr %[[FRAGMENTS]]
// CHECK: %[[FRAGMENT_COUNT:.*]] = llvm.load %[[AT_COUNT]] : !llvm.ptr -> i64
// CHECK: %[[COUNT:.*]] = arith.index_cast %[[FRAGMENT_COUNT]] : i64 to index

// Neither loop carries anything: every lane shares the output, so there is
// no running position for one of them to hold, and nothing for a fragment
// to pass on to the next.
// CHECK: scf.for %[[FRAGMENT:.*]] = %{{.*}} to %[[COUNT]] step %{{.*}} {

// Every lane walks every fragment, reading its own rows of each.
// CHECK: %[[COLUMNS:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
// CHECK: %[[ROWS:.*]] = llvm.load %{{.*}} : !llvm.ptr -> i64
// CHECK: %[[UPPER:.*]] = arith.index_cast %[[ROWS]] : i64 to index
// CHECK: scf.for %[[ROW:.*]] = %[[LOWER]] to %[[UPPER]] step %[[STEP]] {

// CHECK: %[[VALUE:.*]] = func.call @meld_load_payload_i64(%[[COLUMNS]], %{{.*}}, %[[ROW]])

// The lane claims the row it is about to write.
// CHECK: %[[POS:.*]] = func.call @meld_claim_row(%[[WRITTEN]])
// CHECK: func.call @meld_store_field_i64(%[[OUT]], %{{.*}}, %[[POS]], %[[VALUE]])

// So nothing writes the count at the end; the atomic left it behind.
// CHECK-NOT: llvm.store %{{.*}}, %[[WRITTEN]]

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
