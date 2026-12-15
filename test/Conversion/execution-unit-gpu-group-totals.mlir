// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit=target=gpu | FileCheck %s

// Few groups and many rows is every warp of the launch folding into the
// same few slots of the table. Where every measure folds with an atomic
// shared memory has, the block's cache of slots keeps a running total of
// the block's own beside each entry, and the block folds those into the
// table once, below the loops, when every lane of it is done with rows.
//
// A word a measure, and one more whose bits say which measures admitting
// NULL the block gave an answer: three, kept to an even four.
// CHECK: llvm.mlir.global internal @meld_slot_cache_totals_4() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<512 x i64>

// CHECK-LABEL: func.func @meld_unit_0(
// CHECK: %[[TOTALS:.*]] = llvm.mlir.addressof @meld_slot_cache_totals_4 : !llvm.ptr<3>
// CHECK: nvvm.barrier0

// The lane that takes an entry starts its totals at the measures'
// identities, and its answers at none, before it publishes the entry.
// CHECK: llvm.cmpxchg
// CHECK: llvm.getelementptr %[[TOTALS]]
// CHECK: llvm.store %c0_i64, %{{.*}} : i64, !llvm.ptr<3>
// CHECK: llvm.getelementptr %[[TOTALS]]
// CHECK: llvm.store %c0_i64, %{{.*}} : i64, !llvm.ptr<3>
// CHECK: llvm.getelementptr %[[TOTALS]]
// CHECK: llvm.store %c0_i64, %{{.*}} : i64, !llvm.ptr<3>
// CHECK: llvm.store %{{.*}} atomic syncscope("block") release

// The lowest lane of a slot whose entry it has folds the warp's total into
// the entry's, and sets the answers it brings in the entry where they are
// not set already; one without an entry folds into the table.
// CHECK: scf.while
// CHECK: %[[CACHED:.*]] = arith.cmpi sge, %{{.*}}, %c0_i64 : i64
// CHECK: scf.if %[[CACHED]] {
// CHECK: llvm.atomicrmw add %{{.*}} monotonic : !llvm.ptr<3>, i64
// CHECK: llvm.atomicrmw add %{{.*}} monotonic : !llvm.ptr<3>, i64
// CHECK-NOT: meld_store_bit
// CHECK: llvm.atomicrmw _or %{{.*}} monotonic : !llvm.ptr<3>, i64
// CHECK: } else {
// CHECK: call @meld_fold_group_add_nullable_i64(
// CHECK: call @meld_fold_group_add_i64(

// Below the loops: every entry ready folds its totals into its slot, and
// sets the table's answer for a measure admitting NULL that it has one for.
// CHECK: nvvm.barrier0
// CHECK: scf.for
// CHECK: scf.if
// CHECK: call @meld_fold_group_add_i64(%{{.*}}, %c1, %{{.*}}, %{{.*}}, %true, %true)
// CHECK: call @meld_store_bit(
// CHECK: call @meld_fold_group_add_i64(%{{.*}}, %c2, %{{.*}}, %{{.*}}, %true, %true)
// CHECK-NOT: meld_store_bit

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:i64"
  meld.function @count in @arithmetic "count:i64"

  meld.root names ["key", "total", "lines"] {
    %t = meld.named_table ["t"] columns ["k", "x"]
        : !meld.relation<i64, !meld.nullable<i64>>

    %grouped = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: !meld.nullable<i64>):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: !meld.nullable<i64>):
      %total = meld.measure all @sum(%x)
          : (!meld.nullable<i64>) -> !meld.nullable<i64>
      %lines = meld.measure all @count(%x)
          : (!meld.nullable<i64>) -> i64
      meld.yield %total, %lines : !meld.nullable<i64>, i64
    } : !meld.relation<i64, !meld.nullable<i64>, i64>

    meld.yield %grouped : !meld.relation<i64, !meld.nullable<i64>, i64>
  }
}
