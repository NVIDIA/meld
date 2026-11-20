// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit=target=gpu | FileCheck %s

// A GPU lane accumulates over its own rows of every fragment and leaves the
// totals as a row, exactly as a CPU thread does. What lets calls run at once
// is what lets lanes run at once: the runtime folds the rows they leave,
// however many threads left them.

// A lane's validity bit shares a byte with seven rows other lanes may be
// writing, so setting it is one atomic step on the word around it rather
// than a read and a write of the byte.
// CHECK-LABEL: func.func private @meld_store_bit
// CHECK: llvm.atomicrmw _or

// CHECK-LABEL: func.func private @meld_claim_row
// CHECK: llvm.atomicrmw add

// Whether this lane had a row to run at all is a question of the
// fragment, not of the call — a grid wide enough for one may overshoot
// the next — so no single comparison answers it and a loop of its own
// asks every fragment.
// CHECK-LABEL: func.func private @meld_lane_has_rows
// CHECK-SAME: (%{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr, %[[FIRST_ROW:[^:]*]]: index) -> i1
// CHECK: %[[EVER:.*]] = scf.for %{{[^ ]*}} = %{{[^ ]*}} to %{{[^ ]*}} step %{{[^ ]*}} iter_args(%[[SO_FAR:[^ ]*]] = %false) -> (i1)
// CHECK: %[[ROWS:.*]] = arith.index_cast %{{.*}} : i64 to index
// CHECK: %[[HERE:.*]] = arith.cmpi slt, %[[FIRST_ROW]], %[[ROWS]] : index
// CHECK: %[[BY_NOW:.*]] = arith.ori %[[SO_FAR]], %[[HERE]] : i1
// CHECK: scf.yield %[[BY_NOW]] : i1
// CHECK: return %[[EVER]] : i1

// CHECK-LABEL: func.func private @meld_thread_rows
// CHECK: nvvm.read.ptx.sreg.tid.x

// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%{{[^:]*}}: i64, %{{[^:]*}}: i64, %[[FRAGMENTS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %[[WRITTEN:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr)

// CHECK: %[[RANGE:.*]]:2 = call @meld_thread_rows
// CHECK: %[[LOWER:.*]] = arith.index_cast %[[RANGE]]#0

// How many fragments the loop walks is read out of the counts the unit
// was handed, one per input it reads.
// CHECK: %[[AT_COUNT:.*]] = llvm.getelementptr %[[FRAGMENTS]]
// CHECK: %[[FRAGMENT_COUNT:.*]] = llvm.load %[[AT_COUNT]] : !llvm.ptr -> i64
// CHECK: %[[COUNT:.*]] = arith.index_cast %[[FRAGMENT_COUNT]] : i64 to index

// Both loops carry the two values the fold needs and nothing more: the
// sum and whether a value has reached it.
// CHECK: %[[TOTALS:.*]]:2 = scf.for %{{[^ ]*}} = %{{[^ ]*}} to %[[COUNT]] step %{{[^ ]*}}
// CHECK-SAME: iter_args({{[^)]*}}) -> (i64, i1)
// CHECK: %[[UPPER:.*]] = arith.index_cast %{{.*}} : i64 to index
// CHECK: %[[WITHIN:.*]]:2 = scf.for %{{[^ ]*}} = %[[LOWER]] to %[[UPPER]] step %{{[^ ]*}}
// CHECK-SAME: iter_args({{[^)]*}}) -> (i64, i1)
// CHECK: func.call @meld_fold_sum_i64
// CHECK: scf.yield
// CHECK: scf.yield %[[WITHIN]]#0, %[[WITHIN]]#1

// The lane asks after the rows it was dealt, so the row it starts at is
// what it asks about.
// CHECK: %[[EVER:.*]] = call @meld_lane_has_rows(%{{[^,]*}}, %{{[^,]*}}, %[[LOWER]])

// A lane that ran no row in any fragment writes nothing, so a grid wider
// than the rows does not leave rows of the identity behind for the runtime
// to fold in. The lanes that did run write one row each, at the index each
// claimed. Claiming it is also how it is counted, so nothing stores the
// count.
// CHECK: scf.if %[[EVER]] {
// CHECK: func.call @meld_claim_row(%[[WRITTEN]])
// CHECK: func.call @meld_store_field_nullable_i64(%{{.*}}, %{{.*}}, %{{.*}}, %[[TOTALS]]#0,
// CHECK-NOT: llvm.store %{{.*}}, %[[WRITTEN]]

// And that is the whole of it: no second unit to combine the rows.
// CHECK-NOT: func.func @meld_unit

meld.plan version "0.99.0" {
  meld.extension_urn @u "https://example.com/functions_arithmetic.yaml"
  meld.function @sum_i64 in @u "sum:i64"

  meld.root names ["total"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i64>
    %a = meld.aggregate %t keys {
    ^bb0(%x: i64):
      meld.yield
    } measures {
    ^bb0(%x: i64):
      %s = meld.measure all @sum_i64(%x) : (i64) -> !meld.nullable<i64>
      meld.yield %s : !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>>
    meld.yield %a : !meld.relation<!meld.nullable<i64>>
  }
}
