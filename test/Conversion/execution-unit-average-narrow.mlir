// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// An average answers in the type of its values and adds them up in a
// wider one, so the column it folds into is not the column it answers
// from. This is where that is visible: the plan's measure answers in an
// i32 and every part of the unit below is an i64.
//
// It has to be. Values near the top of a type add up past it long before
// their average leaves it — three values of two billion do not fit an i32
// between them, though each of them does and so does their average. A sum
// kept in an i32 would wrap, and wrap once per call, and no division
// afterwards could recover it. Substrait says the same in its own words,
// giving every integral average an intermediate of `i64`.

// CHECK-LABEL: func.func @meld_unit_0(
// CHECK-SAME: %{{[^:]*}}: i64, %{{[^:]*}}: i64, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[OUT:[^:]*]]: !llvm.ptr, %[[WRITTEN:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr)

// CHECK-DAG: %[[FIRST:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[SECOND:.*]] = arith.constant 1 : index

// Two running values and a flag between them, all i64: the sum, whether
// the sum has seen a row, and the count. Both loops carry them, the
// fragments and the rows of one. The i32 the plan asked for appears nowhere
// in the state.
// CHECK: scf.for {{.*}}iter_args({{[^)]*}}) -> (i64, i1, i64)
// CHECK: %[[COLUMNS:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
// CHECK: scf.for {{.*}}iter_args({{[^)]*}}) -> (i64, i1, i64)

// The column is read in the type it is stored in and widened once, on the
// way into the fold. Nothing narrows it back here: that waits for the
// division.
// CHECK: %[[VALUE:.*]] = func.call @meld_load_payload_i32(%[[COLUMNS]], %[[FIRST]],
// CHECK: %[[WIDE:.*]] = arith.extsi %[[VALUE]] : i32 to i64
// CHECK: func.call @meld_fold_sum_i64(%{{.*}}, %{{.*}}, %[[WIDE]],
// CHECK: func.call @meld_fold_count_i64(

// Both columns are written as i64, the sum with the validity bit that
// says whether any row reached it and the count without one, a count of
// no rows being zero rather than NULL.
// CHECK: call @meld_store_field_nullable_i64(%[[OUT]], %[[FIRST]],
// CHECK: call @meld_store_field_i64(%[[OUT]], %[[SECOND]],

// No fold of the measure's own width, and no division: the one is the
// whole point of the widening and the other is the runtime's work.
// CHECK-NOT: @meld_fold_sum_i32
// CHECK-NOT: arith.divsi
// CHECK-NOT: arith.trunci

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg in @arithmetic "avg:i32"

  meld.root names ["mean"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>

    %summary = meld.aggregate %t keys {
    ^bb0(%x: i32):
      meld.yield
    } measures {
    ^bb0(%x: i32):
      %mean = meld.measure all @avg(%x) : (i32) -> !meld.nullable<i32>
      meld.yield %mean : !meld.nullable<i32>
    } : !meld.relation<!meld.nullable<i32>>

    meld.yield %summary : !meld.relation<!meld.nullable<i32>>
  }
}
