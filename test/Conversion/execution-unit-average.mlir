// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// An average is lowered as the two running totals it is the quotient of,
// and the quotient itself is not lowered at all.
//
// It has to be. A unit sees only the fragments it was handed, and an
// average does not fold into itself: the average of two calls' averages is
// not the average of their rows, whatever is done with them afterwards. A
// sum and a count do fold, so those are what the unit keeps, and the one
// division happens where the answer is assembled — by which time every
// call is in and there is one row per group to divide rather than a row per
// row.
//
// So the plan's one measure is two of the unit's columns, and the unit
// below is the one `execution-unit-group-by.mlir` compiles to, though the
// plan there names both columns and this one names neither.

// CHECK-LABEL: func.func @meld_unit_0(
// CHECK-SAME: %{{[^:]*}}: i64, %{{[^:]*}}: i64, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[OUT:[^:]*]]: !llvm.ptr, %[[WRITTEN:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr)

// CHECK-DAG: %[[FIRST:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[SECOND:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[THIRD:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[SIXTH:.*]] = arith.constant 6 : index
// CHECK-DAG: %[[TWO_WORDS:.*]] = arith.constant 2 : i64

// Three columns, not two: the key, the sum and the count. So what follows
// the columns is the seventh pointer, exactly as it is for the two
// measures of `execution-unit-group-by.mlir` — the unit is asked for a
// column the plan never named, and the group table has to be looked for
// past it.
// CHECK: %[[SEVENTH:.*]] = arith.index_cast %[[SIXTH]] : index to i64
// CHECK: %[[AT_TABLE:.*]] = llvm.getelementptr %[[OUT]][%[[SEVENTH]]]
// CHECK: %[[TABLE:.*]] = llvm.load %[[AT_TABLE]]

// A new group starts both columns at the identity of its own fold, and
// there are two of them to start: zero for the sum, in the f64 it is kept
// in, and zero for the count, in an i64. Neither is an average's
// identity, because neither column is an average.
// CHECK: %[[IDENTITIES:.*]] = llvm.alloca %[[TWO_WORDS]] x i64
// CHECK: call @meld_pack_words_f64_i64(%[[IDENTITIES]],

// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK: %[[COLUMNS:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK: %[[KEY:.*]] = func.call @meld_load_payload_i8(%[[COLUMNS]], %[[FIRST]],
// CHECK: %[[FOUND:.*]] = llvm.call @meld_group_slot(%[[TABLE]],
// CHECK: %[[SLOT:.*]] = arith.index_cast %[[FOUND]] : i64 to index

// The two folds, side by side and neither knowing about the other: the
// values add into the second column and the rows that carried them count
// into the third.
// CHECK: func.call @meld_fold_sum_f64(
// CHECK: func.call @meld_store_field_nullable_f64(%[[OUT]], %[[SECOND]], %[[SLOT]],
// CHECK: func.call @meld_fold_count_i64(
// CHECK: func.call @meld_store_field_i64(%[[OUT]], %[[THIRD]], %[[SLOT]],

// Nothing divides. There is no second pass over the table to turn the two
// columns into the one the plan asked for, and no row count either,
// because a grouped unit still says nothing about how many groups it met.
// CHECK-NOT: arith.divf
// CHECK-NOT: scf.for
// CHECK-NOT: llvm.store %{{.*}}, %[[WRITTEN]]
// CHECK-NOT: func.func @meld_unit

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg in @arithmetic "avg:fp64"

  meld.root names ["flag", "mean"] {
    %t = meld.named_table ["t"] columns ["k", "x"]
        : !meld.relation<i8, !meld.nullable<f64>>

    %grouped = meld.aggregate %t keys {
    ^bb0(%k: i8, %x: !meld.nullable<f64>):
      meld.yield %k : i8
    } measures {
    ^bb0(%k: i8, %x: !meld.nullable<f64>):
      %mean = meld.measure all @avg(%x)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %mean : !meld.nullable<f64>
    } : !meld.relation<i8, !meld.nullable<f64>>

    meld.yield %grouped : !meld.relation<i8, !meld.nullable<f64>>
  }
}
