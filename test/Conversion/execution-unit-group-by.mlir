// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// A grouped aggregation builds a hash table in the output buffers it was
// given: a slot is a row, the key columns hold the keys and the measure
// columns the running totals. Which slot a row's keys belong in is the
// runtime's to answer, because nothing in it depends on the plan. Folding
// the row into that slot is arithmetic on a typed value, so the unit does
// it, in the column the answer comes out of.

// A fold is a function of its own, named for the aggregate and the type it
// runs in. A count takes no value: it counts the rows it counts, and
// whether this is one of them is the whole of what it needs. It carries no
// flag saying whether it has seen a row either, because a count of no rows
// is zero and not NULL.
// CHECK-LABEL: func.func private @meld_fold_count_i64
// CHECK-SAME: (%[[ROWS:[^:]*]]: i64, %[[COUNTS:[^:]*]]: i1) -> i64
// CHECK: %[[ONE:.*]] = arith.constant 1 : i64
// CHECK: %[[MORE:.*]] = arith.addi %[[ROWS]], %[[ONE]] : i64
// CHECK: %[[KEPT:.*]] = arith.select %[[COUNTS]], %[[MORE]], %[[ROWS]] : i64
// CHECK: return %[[KEPT]] : i64

// A sum takes both, and answers with both.
// CHECK-LABEL: func.func private @meld_fold_sum_f64
// CHECK-SAME: (%{{[^:]*}}: f64, %{{[^:]*}}: i1, %{{[^:]*}}: f64, %{{[^:]*}}: i1) -> (f64, i1)

// Writing a row of values into the words the runtime reads them from is a
// function of its own as well. What it does depends on the types packed
// and on which of them admit NULL and nothing else, not even on which
// buffer is written, so the name carries the types and the buffer is an
// argument: one function packs the keys of every row, and another the
// identities that go over once.
// CHECK-LABEL: func.func private @meld_pack_words_i64
// CHECK-SAME: (%[[BUFFER:[^:]*]]: !llvm.ptr, %[[KEY:[^:]*]]: i64) -> i64
// CHECK: %[[NO_NULLS:.*]] = arith.constant 0 : i64
// CHECK: %[[AT_KEY:.*]] = llvm.getelementptr %[[BUFFER]][%[[NO_NULLS]]]
// CHECK: llvm.store %[[KEY]], %[[AT_KEY]] : i64, !llvm.ptr
// No key here admits a NULL, so the mask of them is zero and the packing
// answers with the constant.
// CHECK: return %[[NO_NULLS]] : i64

// CHECK: llvm.func @meld_group_slot(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64

// The measures pack the same way, in the order they come in: a float goes
// over as the bits it is written in, and an i64 is the word already.
// CHECK-LABEL: func.func private @meld_pack_words_f64_i64
// CHECK-SAME: (%[[BUFFER:[^:]*]]: !llvm.ptr, %[[SUM:[^:]*]]: f64, %[[COUNT:[^:]*]]: i64) -> i64
// CHECK-DAG: %[[FIRST:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[SECOND:.*]] = arith.constant 1 : i64
// CHECK: %[[AT_SUM:.*]] = llvm.getelementptr %[[BUFFER]][%[[FIRST]]]
// CHECK: %[[SUM_BITS:.*]] = arith.bitcast %[[SUM]] : f64 to i64
// CHECK: llvm.store %[[SUM_BITS]], %[[AT_SUM]] : i64, !llvm.ptr
// CHECK: %[[AT_COUNT:.*]] = llvm.getelementptr %[[BUFFER]][%[[SECOND]]]
// CHECK: llvm.store %[[COUNT]], %[[AT_COUNT]] : i64, !llvm.ptr

// CHECK-LABEL: func.func @meld_unit_0(
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[OUT:[^:]*]]: !llvm.ptr, %[[WRITTEN:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %[[STATUS:[^:]*]]: !llvm.ptr)

// A constant is made once at the top of the unit and used from wherever it
// is wanted, so one zero i64 serves both as what a new group's count starts
// at and as the mask saying no key of a row is NULL.
// CHECK-DAG: %[[TRUE:.*]] = arith.constant true
// CHECK-DAG: %[[ZERO_SUM:.*]] = arith.constant 0.000000e+00 : f64
// CHECK-DAG: %[[ZERO_I64:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[ONE_I64:.*]] = arith.constant 1 : i64
// CHECK-DAG: %[[TWO_I64:.*]] = arith.constant 2 : i64
// CHECK-DAG: %[[SIXTH:.*]] = arith.constant 6 : index

// What the columns cannot say about the table follows them: the seventh
// pointer describes it, and the unit passes it back unread.
// CHECK: %[[SEVENTH:.*]] = arith.index_cast %[[SIXTH]] : index to i64
// CHECK: %[[AT_TABLE:.*]] = llvm.getelementptr %[[OUT]][%[[SEVENTH]]]
// CHECK: %[[TABLE:.*]] = llvm.load %[[AT_TABLE]]

// The keys are handed over in words, in an array per call and not per row.
// CHECK: %[[KEYS:.*]] = llvm.alloca %[[ONE_I64]] x i64

// A new group's measures start at the identity of their aggregate, which
// is a value of a type and so is the unit's to say. It is the same at
// every row, so it is packed once, above the loop: zero for this sum and
// zero for this count.
// CHECK: %[[IDENTITIES:.*]] = llvm.alloca %[[TWO_I64]] x i64
// CHECK: call @meld_pack_words_f64_i64(%[[IDENTITIES]], %[[ZERO_SUM]], %[[ZERO_I64]])

// Neither loop carries anything, unlike the ones a global aggregation
// compiles to: what has been worked out so far is in the table. The table
// was found above both of them, so a key met in two fragments is one group
// of one table rather than a group of each.
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK: %[[COLUMNS:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {

// All the row's keys leave in is the one call, and what comes back is the
// mask the runtime is handed beside them. The unit's status word goes over
// too, because a row that finds no room is what makes it say so.
// CHECK: %[[KEY:.*]] = func.call @meld_load_payload_i64(%[[COLUMNS]],
// CHECK: %[[NULLS:.*]] = func.call @meld_pack_words_i64(%[[KEYS]], %[[KEY]])
// CHECK: %[[FOUND:.*]] = llvm.call @meld_group_slot(%[[TABLE]], %[[STATUS]], %[[KEYS]], %[[NULLS]], %[[IDENTITIES]])

// The table has as many slots as somebody guessed there would be groups,
// so it may have none left to give, and it answers that with a slot that
// is no slot. The row then goes nowhere: there is nothing to fold it into,
// and nothing this call wrote will be kept — it runs again over a bigger
// table. What tells the two answers apart is the sign, which is one test
// and no constant of its own.
//
// Both halves of that answer are worked out before the branch, because a
// table hands them over together and the sign is all that is read of it
// here.
// CHECK: %[[HAS_SLOT:.*]] = arith.cmpi sge, %[[FOUND]], %[[ZERO_I64]] : i64
// CHECK: %[[SLOT:.*]] = arith.index_cast %[[FOUND]] : i64 to index
// CHECK: scf.if %[[HAS_SLOT]] {

// The running total is read out of the group's slot, folded through the
// same function the loop of a global aggregation folds through, and
// written back where it was, so it is in the shape it will be answered in
// the whole time. Where that loop passes the flag it carries, this passes
// a constant true: the slot started at the identity, so there is no first
// value to tell from the rest, and nothing reads the flag back.
// CHECK: %[[TOTAL:.*]] = func.call @meld_load_payload_f64(%[[OUT]], %{{.*}}, %[[SLOT]])
// CHECK: %[[NOT_NULL:.*]] = arith.xori %{{.*}}, %[[TRUE]] : i1
// CHECK: %[[FOLDED:.*]]:2 = func.call @meld_fold_sum_f64(%[[TOTAL]], %[[TRUE]], %{{.*}}, %[[NOT_NULL]])
// CHECK: func.call @meld_store_field_nullable_f64(%[[OUT]], %{{.*}}, %[[SLOT]], %[[FOLDED]]#0,

// The count reads its own column back and folds it the same way, with no
// value to hand over.
// CHECK: %[[ROWS:.*]] = func.call @meld_load_payload_i64(%[[OUT]], %{{.*}}, %[[SLOT]])
// CHECK: %[[COUNTED:.*]] = arith.xori %{{.*}}, %[[TRUE]] : i1
// CHECK: %[[MORE:.*]] = func.call @meld_fold_count_i64(%[[ROWS]], %[[COUNTED]])
// CHECK: func.call @meld_store_field_i64(%[[OUT]], %{{.*}}, %[[SLOT]], %[[MORE]])

// The table is sparse and the rows come out of the front of the buffers,
// so the slots that hold a group are squeezed down to them — but not here.
// That is one pass over the whole table, once per run of the unit rather
// than once per row, so whatever ran the unit asks the runtime for it and
// the unit says nothing about how many rows it answered with.
// CHECK-NOT: meld_group_compact
// CHECK-NOT: llvm.store %{{.*}}, %[[WRITTEN]]

// Nothing of the table itself is left in the unit, and no second unit
// follows to fold what this one left.
// CHECK-NOT: scf.while
// CHECK-NOT: func.func @meld_unit

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["key", "total", "rows"] {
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

    meld.yield %grouped : !meld.relation<i64, !meld.nullable<f64>, i64>
  }
}
