// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// A root becomes one function over rows, run over every fragment of the
// input the call was handed. `start` and `stride` are what let the same body
// serve a CPU thread and a GPU lane, and they go straight into the bounds of
// the loop over a fragment's rows; the loop around that one walks the
// fragments, and only a fragment's columns and its row count change from one
// turn of it to the next.

// A column that admits no NULL is a load and nothing more: no validity
// pointer is read, and there is no second result to carry a flag in, so
// reading the field is reading the payload and the two are one function.
// One function reads every i64 column of every unit, the column it reads
// being an argument like the row; writing one is the mirror of it.
// CHECK-LABEL: func.func private @meld_store_field_i64
// CHECK-SAME: (%{{.*}}: !llvm.ptr, %{{.*}}: index, %{{.*}}: index, %[[STORED:[^:]*]]: i64)
// CHECK: %[[SLOT:.*]] = llvm.getelementptr %{{.*}} -> !llvm.ptr, i64
// CHECK: llvm.store %[[STORED]], %[[SLOT]]

// CHECK-LABEL: func.func private @meld_load_payload_i64
// CHECK-SAME: (%{{.*}}: !llvm.ptr, %{{.*}}: index, %{{.*}}: index) -> i64
// CHECK: %[[VALUES:.*]] = llvm.load
// CHECK: %[[ELEMENT:.*]] = llvm.getelementptr %[[VALUES]]
// CHECK-SAME: -> !llvm.ptr, i64
// CHECK: %[[VALUE:.*]] = llvm.load %[[ELEMENT]] : !llvm.ptr -> i64
// CHECK: return %[[VALUE]]

// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%[[START:[^:]*]]: i64, %[[STRIDE:[^:]*]]: i64, %[[FRAGMENTS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[IN:[^:]*]]: !llvm.ptr, %[[IN_ROWS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[OUT:[^:]*]]: !llvm.ptr, %[[WRITTEN:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %[[ROOM:[^:]*]]: i64,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr)

// The room is read once, above everything: it does not change from row to
// row, and every row is tested against it.
// CHECK-DAG: %[[CAPACITY:.*]] = arith.index_cast %[[ROOM]] : i64 to index

// Which rows a thread runs is the same question in every fragment, so it is
// answered once, above the loop that walks them.
// CHECK-DAG: %[[LOWER:.*]] = arith.index_cast %[[START]]
// CHECK-DAG: %[[STEP:.*]] = arith.index_cast %[[STRIDE]]

// How many fragments the loop walks is read rather than passed in: the
// unit is handed one count per input it reads, and the fragments of one
// are a run of the ones it was given.
// CHECK: %[[AT_COUNT:.*]] = llvm.getelementptr %[[FRAGMENTS]]
// CHECK: %[[FRAGMENT_COUNT:.*]] = llvm.load %[[AT_COUNT]] : !llvm.ptr -> i64
// CHECK: %[[COUNT:.*]] = arith.index_cast %[[FRAGMENT_COUNT]] : i64 to index

// Both loops carry the output row to write next, which is also the count of
// rows written once they are done: a fragment goes on writing where the one
// before it stopped, which is what makes the fragments one run of the unit
// rather than several.
// CHECK: %[[TOTAL:.*]] = scf.for %[[FRAGMENT:.*]] = %{{.*}} to %[[COUNT]]
// CHECK-SAME: step %{{.*}} iter_args(%[[CARRIED:.*]] = %{{.*}}) -> (index)

// A fragment is its own columns and its own row count, and nothing else
// about it differs.
// CHECK: %[[COLUMNS_SLOT:.*]] = llvm.getelementptr %[[IN]]
// CHECK-SAME: -> !llvm.ptr, !llvm.ptr
// CHECK: %[[COLUMNS:.*]] = llvm.load %[[COLUMNS_SLOT]] : !llvm.ptr -> !llvm.ptr
// CHECK: %[[ROWS_SLOT:.*]] = llvm.getelementptr %[[IN_ROWS]]
// CHECK-SAME: -> !llvm.ptr, i64
// CHECK: %[[ROWS:.*]] = llvm.load %[[ROWS_SLOT]] : !llvm.ptr -> i64
// CHECK: %[[UPPER:.*]] = arith.index_cast %[[ROWS]] : i64 to index

// CHECK: %[[WROTE:.*]] = scf.for %[[ROW:.*]] = %[[LOWER]] to %[[UPPER]]
// CHECK-SAME: step %[[STEP]] iter_args(%[[POS:.*]] = %[[CARRIED]]) -> (index)

// CHECK: %[[VALUE:.*]] = func.call @meld_load_payload_i64(%[[COLUMNS]], %{{.*}}, %[[ROW]])

// Nothing filters, so the row is stored where the loop says — but only if
// the buffers run that far. The position is carried on either way, so what
// the loops add up to is every row there was and not every row that fitted,
// which is what the runtime reads to size a second attempt.
// CHECK: %[[WITHIN:.*]] = arith.cmpi ult, %[[POS]], %[[CAPACITY]]
// CHECK: scf.if %[[WITHIN]] {
// CHECK: func.call @meld_store_field_i64(%[[OUT]], %{{.*}}, %[[POS]], %[[VALUE]])
// CHECK: }
// CHECK: %[[NEXT:.*]] = arith.addi %[[POS]], %{{.*}}
// CHECK: scf.yield %[[NEXT]]

// CHECK: scf.yield %[[WROTE]]

// CHECK: %[[WRITTEN_ROWS:.*]] = arith.index_cast %[[TOTAL]] : index to i64
// CHECK: llvm.store %[[WRITTEN_ROWS]], %[[WRITTEN]]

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

// The plan itself is gone: what is left is the code that runs it.
// CHECK-NOT: meld.plan
