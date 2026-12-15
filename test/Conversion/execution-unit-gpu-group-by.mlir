// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit="target=gpu group-folds=lane" | FileCheck %s
// RUN: meld-opt %s --meld-to-execution-unit=target=gpu | FileCheck %s --check-prefix=WARP

// One table in memory every lane of a launch can reach, which is the same
// table a CPU thread builds and the same runtime call that finds a row's
// slot in it. What differs is the fold: a lane folding a row into a group
// is a lane another may be halfway through folding into, so a measure is
// folded with a single atomic on the slot rather than read, folded and
// written back.
//
// A fold is a function of its own, as a load and a store of a field are.
// All that is the measure's own is which atomic folds it and what type it
// folds, and those two are what the function is named for, so measures
// that fold alike are one function however many of them a plan has. What
// is left at the point of the fold is a call: the table, the column, the
// slot, a value, whether the row counts toward the measure, and whether
// the measure has an answer once it is in. The last two are separate
// because a count's answer over no values is zero rather than NULL, so a
// row a count does not count still leaves it with an answer.
//
// They are emitted as they are first needed, which is the reverse of the
// order the measures come in.

// A count folds a one with the same atomic a sum of the type would, and
// the same zero for a row it does not count. What it does not do is leave
// the validity bit alone for such a row: the bit says whether the measure
// has an answer, and this one has had one since the slot was claimed.
// CHECK-LABEL: func.func private @meld_fold_group_add_nullable_i64
// CHECK-SAME: %[[SLOT:[^:]*]]: index, %[[VALUE:[^:]*]]: i64,
// CHECK-SAME: %[[COUNTS:[^:]*]]: i1, %[[ANSWERS:[^:]*]]: i1)
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i64
// CHECK: %[[FOLDED:.*]] = arith.select %[[COUNTS]], %[[VALUE]], %[[ZERO]] : i64
// CHECK: llvm.atomicrmw add %{{.*}}, %[[FOLDED]] monotonic : !llvm.ptr, i64
// CHECK: call @meld_store_bit(%{{.*}}, %[[SLOT]], %[[ANSWERS]])

// An integer least is one instruction, and a signed one: a measure is
// signed everywhere in Meld. A row the measure does not count folds the
// aggregate's identity in rather than branching around the fold, and a
// least starts at the far end of its type so the first value beats it.
// CHECK-LABEL: func.func private @meld_fold_group_min_nullable_i32
// CHECK-SAME: %[[SLOT:[^:]*]]: index, %[[VALUE:[^:]*]]: i32,
// CHECK-SAME: %[[COUNTS:[^:]*]]: i1, %[[ANSWERS:[^:]*]]: i1)
// CHECK: %[[FAR:.*]] = arith.constant 2147483647 : i32
// CHECK: %[[FOLDED:.*]] = arith.select %[[COUNTS]], %[[VALUE]], %[[FAR]] : i32
// CHECK: llvm.atomicrmw min %{{.*}}, %[[FOLDED]] monotonic : !llvm.ptr, i32

// Whether the group has an answer is the measure's validity bit, and a bit
// is only ever set into, so a row that gives it one says so and a row that
// does not leaves it as it found it. This is why a measure over a column
// that admits no NULL still answers one: a group that met no row at all
// has nobody to set its bit.
// CHECK: call @meld_store_bit(%{{.*}}, %[[SLOT]], %[[ANSWERS]])

// A least of two floats is the same one atomic, folding a NaN for a row
// it does not count. Which least it is matters: `fmin` is the one ignoring
// NaN, the fold the loop over rows does, so a NaN orders above every
// number whichever of the two folded it, and a NaN is what the least
// starts at, not an infinity, so a group of NaNs answers one. A card has
// no such instruction and the backend spells one out of a compare and
// exchange, which is its business and not the unit's.
// CHECK-LABEL: func.func private @meld_fold_group_fmin_nullable_f64
// CHECK-SAME: %[[VALUE:[^:]*]]: f64, %[[COUNTS:[^:]*]]: i1, %{{[^:]*}}: i1)
// CHECK: %[[NAN:.*]] = arith.constant 0x7FF8000000000000 : f64
// CHECK: %[[FOLDED:.*]] = arith.select %[[COUNTS]], %[[VALUE]], %[[NAN]] : f64
// CHECK: llvm.atomicrmw fmin %{{.*}}, %[[FOLDED]] monotonic : !llvm.ptr, f64

// A sum differs only in the atomic and the identity: adding zero leaves a
// running total as it was, which is what a NULL is to do to it.
// CHECK-LABEL: func.func private @meld_fold_group_fadd_nullable_f64
// CHECK-SAME: %[[VALUE:[^:]*]]: f64, %[[COUNTS:[^:]*]]: i1, %{{[^:]*}}: i1)
// CHECK: %[[FZERO:.*]] = arith.constant 0.000000e+00 : f64
// CHECK: %[[FOLDED:.*]] = arith.select %[[COUNTS]], %[[VALUE]], %[[FZERO]] : f64
// CHECK: llvm.atomicrmw fadd %{{.*}}, %[[FOLDED]] monotonic : !llvm.ptr, f64

// CHECK-DAG: llvm.mlir.global internal @meld_slot_cache_states() {addr_space = 3 : i32, alignment = 8 : i64} : !llvm.array<128 x i32>
// CHECK-DAG: llvm.mlir.global internal @meld_slot_cache_slots() {addr_space = 3 : i32, alignment = 8 : i64} : !llvm.array<128 x i64>
// CHECK-DAG: llvm.mlir.global internal @meld_slot_cache_keys_2() {addr_space = 3 : i32, alignment = 8 : i64} : !llvm.array<256 x i64>
// CHECK: llvm.func @meld_group_slot(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64

// CHECK-LABEL: func.func @meld_unit_0(

// The column a fold writes to is a constant, and a constant is made once
// at the top of the unit and used from wherever it is wanted.
// CHECK-DAG: %[[ALWAYS:.*]] = arith.constant true
// CHECK-DAG: %[[SUM:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[LEAST:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[PART:.*]] = arith.constant 3 : index
// CHECK-DAG: %[[FREIGHT:.*]] = arith.constant 4 : index
// CHECK-DAG: %[[LINES:.*]] = arith.constant 5 : index

// A block keeps the slots its lanes have found in shared memory, by the
// words of their keys, and clears it above the loops before any lane reads
// it. A row reads its entry with an acquire at the block's scope and asks
// the table only where the entry is not its keys'. A lane that asked takes
// an empty entry and publishes what the table told it with a release.
// CHECK-DAG: %[[STATES:.*]] = llvm.mlir.addressof @meld_slot_cache_states : !llvm.ptr<3>
// CHECK: nvvm.barrier0
// CHECK: llvm.load %{{.*}} atomic syncscope("block") acquire
// CHECK: %[[LOOKUP:.*]]:3 = scf.if %{{.*}} -> (index, i1, i64) {
// CHECK: %[[FOUND:.*]] = llvm.call @meld_group_slot(

// A table full of other groups has no slot for this row, and says so with
// a slot that is no slot: every fold of the row is skipped, the same as on
// the CPU, because nothing of a launch that outgrew its table is kept.
// CHECK: %[[HAS_SLOT:.*]] = arith.cmpi sge, %[[FOUND]], %{{.*}} : i64
// CHECK: %[[ASKED:.*]] = arith.index_cast %[[FOUND]] : i64 to index
// CHECK: llvm.cmpxchg %{{.*}} syncscope("block") monotonic monotonic : !llvm.ptr<3>, i32
// CHECK: llvm.store %{{.*}} atomic syncscope("block") release
// CHECK: scf.yield %[[ASKED]], %[[HAS_SLOT]], %{{.*}} : index, i1, i64
// CHECK: scf.if %[[LOOKUP]]#1 {

// One call a measure, all of them into the slot the row's keys came to. A
// measure over a column that admits NULL counts the row when the value is
// not one; a measure over a column that does not counts it always.
// CHECK: %[[COUNTED:.*]] = arith.xori %{{.*}}, %{{.*}} : i1
// CHECK: call @meld_fold_group_fadd_nullable_f64(%{{.*}}, %[[SUM]], %[[LOOKUP]]#0, %{{.*}}, %[[COUNTED]], %{{.*}})
// CHECK: call @meld_fold_group_fmin_nullable_f64(%{{.*}}, %[[LEAST]], %[[LOOKUP]]#0, %{{.*}}, %{{.*}}, %{{.*}})
// CHECK: call @meld_fold_group_min_nullable_i32(%{{.*}}, %[[PART]], %[[LOOKUP]]#0, %{{.*}}, %[[ALWAYS]], %[[ALWAYS]])

// The second sum is the first sum's function again, at another column:
// what the two measures differ in is all in the call.
// CHECK: call @meld_fold_group_fadd_nullable_f64(%{{.*}}, %[[FREIGHT]], %[[LOOKUP]]#0, %{{.*}}, %{{.*}}, %{{.*}})

// The count over the same column as the sum and the least: it folds a one
// rather than the value, and the two bits it is handed differ. The row
// counts only if the value is there; the answer is there either way.
// CHECK: %[[COUNTS:.*]] = arith.xori %{{.*}}, %{{.*}} : i1
// CHECK: call @meld_fold_group_add_nullable_i64(%{{.*}}, %[[LINES]], %[[LOOKUP]]#0, %{{.*}}, %[[COUNTS]], %[[ALWAYS]])

// The table goes back to the host as the launch left it. Squeezing it is
// one pass over the whole of it that has to happen exactly once, and
// every lane of a launch runs the same code.
// CHECK-NOT: meld_group_compact

// Folded by warp, which is the default, the lanes with the same keys find
// each other by them, and only the lowest asks the table for their slot,
// which it hands the rest; a lane the table had no room for gets -1. The
// lanes on one slot are then the lanes with the same keys. Whether a group
// has an answer is one vote among them, taken before the lanes add up what
// they bring, in rounds for as long as any lane still has a peer to take
// in. Only the lowest lane of each slot folds, with the functions a lane
// folding alone calls, and what it folds counts.
// WARP-LABEL: func.func @meld_unit_0(
// WARP: %[[MASK:.*]] = llvm.call_intrinsic "llvm.nvvm.activemask"() : () -> i32
// WARP: %[[MATCHED:.*]] = nvvm.match.sync any %[[MASK]], %{{.*}} : i64 -> i32
// WARP: %[[PEERS:.*]] = arith.andi %[[MASK]], %[[MATCHED]] : i32
// WARP: %[[LEADER:.*]] = "llvm.intr.cttz"(%[[PEERS]])
// WARP: scf.if %{{.*}} -> (i64, i64) {
// WARP: llvm.call @meld_group_slot(
// WARP: } else {
// WARP: nvvm.shfl.sync idx %[[MASK]], %{{.*}}, %[[LEADER]]
// WARP-NOT: nvvm.match.sync
// WARP: nvvm.vote.sync ballot %[[MASK]]
// WARP: scf.while
// WARP: nvvm.vote.sync any %[[MASK]]
// WARP: nvvm.shfl.sync idx %[[MASK]]
// WARP: "llvm.intr.cttz"(%[[PEERS]])
// WARP: scf.if
// WARP: call @meld_fold_group_fadd_nullable_f64(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %true, %{{.*}})
// WARP-NOT: call @meld_fold_group
// WARP: call @meld_fold_group_fmin_nullable_f64

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @min_price in @arithmetic "min:fp64"
  meld.function @min_part in @arithmetic "min:i32"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["key", "total", "cheapest", "smallest_part", "freight",
                   "lines"] {
    %t = meld.named_table ["t"] columns ["k", "x", "p", "f"]
        : !meld.relation<i64, !meld.nullable<f64>, i32, !meld.nullable<f64>>

    %grouped = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: !meld.nullable<f64>, %p: i32, %f: !meld.nullable<f64>):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: !meld.nullable<f64>, %p: i32, %f: !meld.nullable<f64>):
      %total = meld.measure all @sum(%x)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %cheapest = meld.measure all @min_price(%x)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %smallest = meld.measure all @min_part(%p) : (i32) -> !meld.nullable<i32>
      // A second sum, over another column, to fold the same way as the
      // first and so through the same function.
      %freight = meld.measure all @sum(%f)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      // A count over the same column the sum and the least are over, which
      // is where the two bits a fold is handed part ways: the same NULL
      // that keeps a row out of the sum leaves the count with the answer
      // it already had.
      %lines = meld.measure all @count(%x)
          : (!meld.nullable<f64>) -> !meld.nullable<i64>
      meld.yield %total, %cheapest, %smallest, %freight, %lines
          : !meld.nullable<f64>, !meld.nullable<f64>, !meld.nullable<i32>,
            !meld.nullable<f64>, !meld.nullable<i64>
    } : !meld.relation<i64, !meld.nullable<f64>, !meld.nullable<f64>,
                       !meld.nullable<i32>, !meld.nullable<f64>,
                       !meld.nullable<i64>>

    meld.yield %grouped
        : !meld.relation<i64, !meld.nullable<f64>, !meld.nullable<f64>,
                         !meld.nullable<i32>, !meld.nullable<f64>,
                         !meld.nullable<i64>>
  }
}
