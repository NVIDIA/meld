// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s
// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s --check-prefix=GONE

// One function per scheme, taking where the column's buffers begin.
// CHECK-LABEL: func.func private @meld_load_encoded_shipdate
// CHECK-SAME: (%[[TABLE:[^:]*]]: !llvm.ptr, %[[FIRST:[^:]*]]: index, %[[ROW:[^:]*]]: index) -> i32
// CHECK: %[[CHUNK:.*]] = arith.divui %[[ROW]], %{{.*}} : index
// CHECK: %[[POSITION:.*]] = arith.remui %[[ROW]], %{{.*}} : index
// CHECK: llvm.getelementptr %[[TABLE]]
// CHECK: %[[DATA:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
// CHECK: arith.addi %[[FIRST]], %{{.*}} : index
// CHECK: llvm.getelementptr %[[TABLE]]
// CHECK: %[[OFFSETS:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr

// CHECK: %[[CHUNK32:.*]] = arith.index_cast %[[CHUNK]] : index to i32
// CHECK: %[[AT_OFFSET:.*]] = llvm.getelementptr inbounds %[[OFFSETS]][%[[CHUNK32]]]
// CHECK: %[[OFFSET:.*]] = llvm.load %[[AT_OFFSET]] invariant
// CHECK: %[[BASE:.*]] = llvm.getelementptr inbounds %[[DATA]][%[[OFFSET]]]
// CHECK: %[[POSITION32:.*]] = arith.index_cast %[[POSITION]] : index to i32
// CHECK: %[[AT:.*]] = llvm.getelementptr inbounds %[[BASE]][%[[POSITION32]]]
// CHECK: %[[VALUE:.*]] = llvm.load %[[AT]] invariant
// CHECK: return %[[VALUE]] : i32

// CHECK-LABEL: func.func private @meld_load_encoded_quantity
// CHECK-SAME: (%{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: index, %{{[^:]*}}: index) -> i32
// CHECK: llvm.intr.fshr
// CHECK: arith.xori
// CHECK: %[[DECODED:.*]] = arith.addi
// CHECK: return %[[DECODED]] : i32

// NULLs come from the column's own validity bitmap.
// CHECK-LABEL: func.func private @meld_load_encoded_nullable_quantity
// CHECK-SAME: (%[[TABLE:[^:]*]]: !llvm.ptr, %[[COLUMN:[^:]*]]: index, %[[FIRST:[^:]*]]: index,
// CHECK-SAME: %[[ROW:[^:]*]]: index) -> (i32, i1)
// CHECK: %[[PAYLOAD:.*]] = call @meld_load_encoded_quantity(%[[TABLE]], %[[FIRST]], %[[ROW]])
// CHECK: arith.muli %[[COLUMN]]
// CHECK: %[[IS_NULL:.*]] = scf.if
// CHECK: func.call @meld_load_bit
// CHECK: return %[[PAYLOAD]], %[[IS_NULL]]

// Channels follow the six pointers of three columns.
// CHECK-LABEL: func.func @meld_unit_0
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[C6:.*]] = arith.constant 6 : index
// CHECK-DAG: %[[C11:.*]] = arith.constant 11 : index
// CHECK: %{{.*}}:2 = func.call @meld_load_encoded_nullable_quantity(%[[COLUMNS:[^,]*]], %[[C0]], %[[C6]], %[[ROW:[^)]*]])
// CHECK: func.call @meld_load_payload_f64(%[[COLUMNS]], %[[C1]], %[[ROW]])
// CHECK: func.call @meld_load_encoded_shipdate(%[[COLUMNS]], %[[C11]], %[[ROW]])

// CHECK-LABEL: func.func @meld_unit_1
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : index
// CHECK: func.call @meld_load_encoded_quantity(%{{.*}}, %[[C2]], %{{.*}})

codec.scheme @quantity : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i32>
  %zigzag = codec.zigzag %deltas node 1 : !codec.strided<i32>
  %min, %bits, %packed = codec.bitpack %zigzag node 2 : !codec.strided<i32>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i32>, !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}

codec.scheme @shipdate : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %data = codec.raw %column node 0 : !codec.strided<i32>
  codec.channels %data : !codec.compact<i32>
}

meld.plan version "0.99.0" {
  meld.root names ["quantity", "price", "shipdate"] {
    %t = meld.named_table ["lineitem"] columns ["l_quantity", "l_extendedprice", "l_shipdate"]
        {codec.schemes = {l_quantity = @quantity, l_shipdate = @shipdate}}
        : !meld.relation<!meld.nullable<i32>, f64, !meld.date>
    meld.yield %t : !meld.relation<!meld.nullable<i32>, f64, !meld.date>
  }

  meld.root names ["quantity"] {
    %t = meld.named_table ["lineitem"] columns ["l_quantity"]
        {codec.schemes = {l_quantity = @quantity}} : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// GONE-NOT: codec.scheme
