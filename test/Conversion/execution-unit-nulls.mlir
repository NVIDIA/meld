// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s
// RUN: meld-opt %s --meld-to-execution-unit --inline | FileCheck %s --check-prefix=INLINED

// A nullable column is a payload and a flag. Arrow leaves out a validity
// bitmap when nothing in the column is NULL, so the flag has to allow for
// the pointer being absent.

// Reading and writing a bit are functions of their own, shared by every
// unit: byte `index / 8`, and within it the bit `index % 8` from the least
// significant end. Private, so that inlining them leaves nothing behind.

// CHECK-LABEL: func.func private @meld_store_bit
// CHECK-SAME: (%[[TARGET:.*]]: !llvm.ptr, %{{.*}}: index, %[[SET:.*]]: i1)
// The buffer arrives zeroed, so a bit is set and never cleared: the byte is
// read, the one bit is or-ed in, and the byte goes back.
// CHECK: %[[MASK:.*]] = arith.shli
// CHECK: %[[BITS:.*]] = arith.select %[[SET]], %[[MASK]]
// CHECK: %[[BYTE_SET:.*]] = arith.ori %{{.*}}, %[[BITS]]
// CHECK: llvm.store %[[BYTE_SET]]

// Writing the column is a function as well, and a nullable one takes both
// halves of the field: the payload goes to the values buffer, the flag to the
// validity bitmap.
// CHECK-LABEL: func.func private @meld_store_field_nullable_i1
// CHECK-SAME: (%{{.*}}: !llvm.ptr, %{{.*}}: index, %[[ROW:[^:]*]]: index,
// CHECK-SAME: %[[PAYLOAD:[^:]*]]: i1, %[[IS_NULL:[^:]*]]: i1)
// CHECK: call @meld_store_bit(%{{.*}}, %[[ROW]], %[[PAYLOAD]])
// A set bit means valid, so it is the flag negated that gets written.
// CHECK: %[[VALID:.*]] = arith.xori %[[IS_NULL]]
// CHECK: call @meld_store_bit(%{{.*}}, %[[ROW]], %[[VALID]])

// CHECK-LABEL: func.func private @meld_load_bit
// CHECK-SAME: (%[[BITMAP:.*]]: !llvm.ptr, %[[INDEX:.*]]: index) -> i1
// CHECK: %[[BYTE_INDEX:.*]] = arith.shrui %[[INDEX]], %{{.*}} : index
// CHECK: %[[BYTE_POINTER:.*]] = llvm.getelementptr %[[BITMAP]][%{{.*}}]
// CHECK: %[[BYTE:.*]] = llvm.load %[[BYTE_POINTER]] : !llvm.ptr -> i8
// CHECK: %[[BIT_INDEX:.*]] = arith.andi %[[INDEX]], %{{.*}} : index
// CHECK: %[[SHIFTED:.*]] = arith.shrui %[[BYTE]], %{{.*}} : i8
// CHECK: %[[BIT:.*]] = arith.trunci %[[SHIFTED]] : i8 to i1
// CHECK: return %[[BIT]]

// Reading the column is one function too, and a nullable one answers with
// both halves of the field at once: the payload from the function that
// reads a column of this type whether or not it admits NULL, and the flag
// from the validity bitmap beside it.
// CHECK-LABEL: func.func private @meld_load_field_nullable_i1
// CHECK-SAME: (%{{.*}}: !llvm.ptr, %{{.*}}: index, %{{.*}}: index) -> (i1, i1)
// A constant is made once at the top of the function that wants it and
// used from wherever it is wanted, however deep in the body that is.
// CHECK-DAG: %[[TRUE:.*]] = arith.constant true
// CHECK-DAG: %[[FALSE:.*]] = arith.constant false
// CHECK: %[[PAYLOAD:.*]] = call @meld_load_payload_i1
// CHECK: %[[NONE:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK: %[[ABSENT:.*]] = llvm.icmp "eq" %{{.*}}, %[[NONE]]
// CHECK: %[[IS_NULL:.*]] = scf.if %[[ABSENT]] -> (i1) {
// CHECK:   scf.yield %[[FALSE]]
// CHECK: } else {
// The bit says valid, so the flag is its negation.
// CHECK:   %[[VALID:.*]] = func.call @meld_load_bit
// CHECK:   %[[NEGATED:.*]] = arith.xori %[[VALID]], %[[TRUE]]
// CHECK:   scf.yield %[[NEGATED]]
// CHECK: }
// CHECK: return %[[PAYLOAD]], %[[IS_NULL]]

// CHECK-LABEL: func.func @meld_unit_0
// CHECK: %[[FIELD:.*]]:2 = func.call @meld_load_field_nullable_i1

// A NULL condition drops the row, so the guard is the payload and the flag
// together, not the payload alone.
// CHECK: %[[NOT_NULL:.*]] = arith.xori %[[FIELD]]#1
// CHECK: %[[KEEP:.*]] = arith.andi %[[FIELD]]#0, %[[NOT_NULL]]
// CHECK: scf.if %[[KEEP]]

// The row that survives is written as a whole field, flag and all.
// CHECK: func.call @meld_store_field_nullable_i1
// CHECK-SAME: %[[FIELD]]#0, %[[FIELD]]#1)

// What the compile pipelines do with the calls, and the reason the
// functions are private: once nothing calls them, the inliner drops them
// and the module is left with the units alone. The inliner reaches a call
// only through the dialect interfaces the drivers register, so this is also
// what says they still do.
// INLINED-NOT: meld_load_bit
// INLINED-NOT: meld_store_bit
// INLINED-NOT: meld_load_payload
// INLINED-NOT: meld_load_field
// INLINED-NOT: meld_store_field
// INLINED-LABEL: func.func @meld_unit_0
// INLINED: arith.shrui
// INLINED: arith.trunci

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"]
        : !meld.relation<!meld.nullable<i1>>
    %kept = meld.filter %t {
    ^bb0(%x: !meld.nullable<i1>):
      meld.yield %x : !meld.nullable<i1>
    }
    meld.yield %kept : !meld.relation<!meld.nullable<i1>>
  }
}
