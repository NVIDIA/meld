// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// A join is nested loops and nothing else: the table read first on the
// outside, the one read second on the inside, and the body of the unit at
// the bottom of all four of them seeing one pair at a time. Where a unit
// over one table has a fragment loop around a row loop, a unit over two
// has that twice over.

// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%{{[^:]*}}: i64, %{{[^:]*}}: i64, %[[FRAGMENTS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[INPUTS:[^:]*]]: !llvm.ptr, %[[ROWS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[OUT:[^:]*]]: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr)

// Both inputs' fragments are in the one array the unit was handed, so
// which of them are whose is the counts: the first input's are the run at
// the front, and the second's the run after it.
// CHECK: %[[AT_LEFT:.*]] = llvm.getelementptr %[[FRAGMENTS]][%{{.*}}]
// CHECK: %[[LEFT_COUNT:.*]] = llvm.load %[[AT_LEFT]] : !llvm.ptr -> i64
// CHECK: %[[LEFT_LIMIT:.*]] = arith.index_cast %[[LEFT_COUNT]] : i64 to index

// The left table's fragments, which are the ones this call was given to
// run, and its rows, which are the ones this thread's stride steps over.
// CHECK: scf.for %[[LEFT_FRAGMENT:[^ ]*]] = %{{[^ ]*}} to %[[LEFT_LIMIT]]
// CHECK: %[[LEFT_TABLE:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
// CHECK: %[[LEFT_ROWS:.*]] = arith.index_cast %{{.*}} : i64 to index
// CHECK: scf.for %[[LEFT_ROW:[^ ]*]] = %{{[^ ]*}} to %[[LEFT_ROWS]]
// CHECK: func.call @meld_load_payload_i64(%[[LEFT_TABLE]], %{{.*}}, %[[LEFT_ROW]])

// Inside that row, the right table: all of its fragments, from where the
// left's end to one count further on, because every row of it may pair
// with the row the loops above are on.
// CHECK: %[[AT_FIRST:.*]] = llvm.getelementptr %[[FRAGMENTS]][%{{.*}}]
// CHECK: %[[FIRST_COUNT:.*]] = llvm.load %[[AT_FIRST]] : !llvm.ptr -> i64
// CHECK: %[[RIGHT_FIRST:.*]] = arith.index_cast %[[FIRST_COUNT]] : i64 to index
// CHECK: %[[AT_RIGHT:.*]] = llvm.getelementptr %[[FRAGMENTS]][%{{.*}}]
// CHECK: %[[RIGHT_COUNT:.*]] = llvm.load %[[AT_RIGHT]] : !llvm.ptr -> i64
// CHECK: %[[RIGHT_SPAN:.*]] = arith.index_cast %[[RIGHT_COUNT]] : i64 to index
// CHECK: %[[RIGHT_LIMIT:.*]] = arith.addi %[[RIGHT_FIRST]], %[[RIGHT_SPAN]] : index
// CHECK: scf.for %[[RIGHT_FRAGMENT:[^ ]*]] = %[[RIGHT_FIRST]] to %[[RIGHT_LIMIT]]

// The right table's rows, every one of them: no start and no stride, the
// work having been divided up by the loops outside.
// CHECK: %[[RIGHT_TABLE:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
// CHECK: %[[RIGHT_ROWS:.*]] = arith.index_cast %{{.*}} : i64 to index
// CHECK: scf.for %[[RIGHT_ROW:[^ ]*]] = %c0{{[^ ]*}} to %[[RIGHT_ROWS]] step %c1
// CHECK: func.call @meld_load_payload_f64(%[[RIGHT_TABLE]], %{{.*}}, %[[RIGHT_ROW]])

// And the pair, written as one row: the left's fields and then the
// right's, which is what the join's result type says they are.
// CHECK: func.call @meld_store_field_i64(%[[OUT]],
// CHECK: func.call @meld_store_field_f64(%[[OUT]],

// Where the next row goes is carried out through all four loops, so a
// fragment of the right table picks up after the one before it just as a
// fragment of the left does.
// CHECK: scf.yield
// CHECK: scf.yield
// CHECK: scf.yield
// CHECK: scf.yield

meld.plan version "0.99.0" {
  meld.root names ["orderkey", "balance"] {
    %orders = meld.named_table ["orders"] columns ["o_orderkey"] : !meld.relation<i64>
    %customer = meld.named_table ["customer"] columns ["c_acctbal"] : !meld.relation<f64>

    %paired = meld.cross_join %orders, %customer
        : !meld.relation<i64>, !meld.relation<f64>

    meld.yield %paired : !meld.relation<i64, f64>
  }
}
