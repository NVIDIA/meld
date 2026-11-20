// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// The right table's fragment loop and row loop become one loop over the
// rows a table says could agree.

// A row id says which fragment the row is in and where in it.
// CHECK-LABEL: func.func private @meld_bucket_row
// CHECK-SAME: (%{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: index, %[[FIRST:[^:]*]]: index) -> (index, index)
// CHECK: %[[AT_ID:.*]] = llvm.getelementptr
// CHECK: %[[ID:.*]] = llvm.load %[[AT_ID]] : !llvm.ptr -> i64
// CHECK: %[[HIGH:.*]] = arith.shrui %[[ID]], %c32{{[^ ]*}} : i64
// CHECK: %[[FRAGMENT:.*]] = arith.addi %[[FIRST]], %{{.*}} : index
// CHECK: %[[LOW:.*]] = arith.andi %[[ID]], %c4294967295{{[^ ]*}} : i64
// CHECK: %[[ROW:.*]] = arith.index_cast %[[LOW]] : i64 to index
// CHECK: return %[[FRAGMENT]], %[[ROW]] : index, index

// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%{{[^:]*}}: i64, %{{[^:]*}}: i64, %[[FRAGMENTS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[INPUTS:[^:]*]]: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[JOINS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %[[OUT:[^:]*]]: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr)

// What a probe needs above the loops.
// CHECK: %[[AT_TABLE:.*]] = llvm.getelementptr %[[JOINS]][%{{.*}}]
// CHECK: %[[TABLE:.*]] = llvm.load %[[AT_TABLE]] : !llvm.ptr -> !llvm.ptr
// CHECK: %[[BUILD_FIRST:.*]] = arith.index_cast %{{.*}} : i64 to index
// CHECK: %[[KEYS:.*]] = llvm.alloca
// CHECK: %[[FOUND:.*]] = llvm.alloca

// The probe side, read as any other driving table is.
// CHECK: scf.for %{{[^ ]*}} = %{{[^ ]*}} to %{{[^ ]*}}
// CHECK: scf.for %[[PROBE_ROW:[^ ]*]] = %{{[^ ]*}} to %{{[^ ]*}}
// CHECK: %[[KEY:.*]] = func.call @meld_load_payload_i64

// The keys, and the rows that may agree with them.
// CHECK: %[[NULLS:.*]] = func.call @meld_pack_words_i64(%[[KEYS]], %[[KEY]])
// CHECK: %[[ROWS:.*]] = llvm.call @meld_join_rows(%[[TABLE]], %[[KEYS]], %[[NULLS]], %[[FOUND]])
// CHECK: %[[COUNT:.*]] = llvm.load %[[FOUND]] : !llvm.ptr -> i64
// CHECK: %[[LIMIT:.*]] = arith.index_cast %[[COUNT]] : i64 to index

// One loop in place of two, over the bucket's ids.
// CHECK: scf.for %[[CANDIDATE:[^ ]*]] = %c0{{[^ ]*}} to %[[LIMIT]] step %c1
// CHECK: %[[NAMED:.*]]:2 = func.call @meld_bucket_row(%[[ROWS]], %[[CANDIDATE]], %[[BUILD_FIRST]])
// CHECK: %[[AT_BUILD:.*]] = llvm.getelementptr %[[INPUTS]][%{{.*}}]
// CHECK: %[[BUILD:.*]] = llvm.load %[[AT_BUILD]] : !llvm.ptr -> !llvm.ptr
// CHECK: %[[BUILD_KEY:.*]] = func.call @meld_load_payload_i64(%[[BUILD]], %{{.*}}, %[[NAMED]]#1)
// CHECK: func.call @meld_load_payload_i64(%[[BUILD]], %{{.*}}, %[[NAMED]]#1)

// And the condition, over the pair. The table said these rows may agree;
// this is what says they do.
// CHECK: %[[SAME:.*]] = arith.cmpi eq, %[[KEY]], %[[BUILD_KEY]] : i64
// CHECK: scf.if %[[SAME]]
// CHECK: func.call @meld_store_field_i64(%[[OUT]],

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["orderkey", "quantity"] {
    %orders = meld.named_table ["orders"] columns ["o_orderkey"] : !meld.relation<i64>
    %lines = meld.named_table ["orderlines"]
        columns ["l_orderkey", "l_quantity"] : !meld.relation<i64, i64>

    %paired = meld.cross_join %orders, %lines
        : !meld.relation<i64>, !meld.relation<i64, i64>

    %matched = meld.filter %paired {
    ^bb0(%orderkey: i64, %key: i64, %quantity: i64):
      %same = meld.call @equal(%orderkey, %key) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %answer = meld.project %matched {
    ^bb0(%orderkey: i64, %key: i64, %quantity: i64):
      meld.yield %orderkey, %quantity : i64, i64
    } : !meld.relation<i64, i64>

    meld.yield %answer : !meld.relation<i64, i64>
  }
}
