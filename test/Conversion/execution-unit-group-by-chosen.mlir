// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// A projection above an aggregation that only chooses among its columns
// is not lowered into the unit at all, and this is what that looks like:
// the unit here is the one `execution-unit-group-by.mlir` compiles to,
// though the root above it answers with the total before the key and
// does not answer with the count at all.
//
// It has to be. A unit does not work out what a measure comes to — it
// leaves the running totals of its own call, which the answer's
// measures are only the fold of — so there is nothing for a projection
// to read until every call is in, by which time there are no rows to
// run it over. What a choice can still say is which column goes where,
// and saying it moves no value, so whoever assembles the answer says it
// by reading the columns in the order asked for.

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

// The output buffers are the group table, and a table has the key and
// both measures whatever the root shows of them: the key is what a slot
// is found by, and a measure the root drops is still a column a row is
// folded into. So what follows the columns is the seventh pointer, as it
// is for a root that shows all three — and not the fifth, which is where
// it would be if the buffers held only the two columns answered with.
// CHECK: %[[SEVENTH:.*]] = arith.index_cast %[[SIXTH]] : index to i64
// CHECK: %[[AT_TABLE:.*]] = llvm.getelementptr %[[OUT]][%[[SEVENTH]]]
// CHECK: %[[TABLE:.*]] = llvm.load %[[AT_TABLE]]

// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK: %[[COLUMNS:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK: %[[KEY:.*]] = func.call @meld_load_payload_i64(%[[COLUMNS]], %[[FIRST]],
// CHECK: %[[FOUND:.*]] = llvm.call @meld_group_slot(%[[TABLE]],
// CHECK: %[[SLOT:.*]] = arith.index_cast %[[FOUND]] : i64 to index

// Each measure folds into the column the table keeps it in, which is its
// place among the keys and measures and not its place in the answer: the
// total into the second column though the root answers with it first,
// and the count into the third though the root does not answer with it.
// CHECK: func.call @meld_store_field_nullable_f64(%[[OUT]], %[[SECOND]], %[[SLOT]],
// CHECK: func.call @meld_store_field_i64(%[[OUT]], %[[THIRD]], %[[SLOT]],

// Nothing was emitted for the choice: no second pass over the table to
// put the columns where the root asked for them, and no row count either,
// because a grouped unit still says nothing about how many groups it met.
// CHECK-NOT: scf.for
// CHECK-NOT: llvm.store %{{.*}}, %[[WRITTEN]]
// CHECK-NOT: func.func @meld_unit

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["total", "key"] {
    %t = meld.named_table ["t"] columns ["k", "x"]
        : !meld.relation<i64, !meld.nullable<f64>>

    %grouped = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: !meld.nullable<f64>):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: !meld.nullable<f64>):
      %total = meld.measure all @sum(%x)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %rows = meld.measure all @count(%x) : (!meld.nullable<f64>) -> i64
      meld.yield %total, %rows : !meld.nullable<f64>, i64
    } : !meld.relation<i64, !meld.nullable<f64>, i64>

    %chosen = meld.project %grouped {
    ^bb0(%k: i64, %total: !meld.nullable<f64>, %rows: i64):
      meld.yield %total, %k : !meld.nullable<f64>, i64
    } : !meld.relation<!meld.nullable<f64>, i64>

    meld.yield %chosen : !meld.relation<!meld.nullable<f64>, i64>
  }
}
