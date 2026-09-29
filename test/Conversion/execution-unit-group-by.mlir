// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// A grouped aggregation builds a hash table in the output buffers it was
// given: a slot is a row, the key columns hold the keys and the measure
// columns the running totals. Which slot a row's keys belong in is the
// runtime's to answer, because nothing in it depends on the plan. Folding
// the row into that slot is arithmetic on a typed value, so the unit does
// it, in the column the answer comes out of.

// CHECK: llvm.func @meld_group_compact(!llvm.ptr) -> i64
// CHECK: llvm.func @meld_group_slot(!llvm.ptr, !llvm.ptr, i64) -> i64

// CHECK-LABEL: func.func @meld_unit_0(
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %[[OUT:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %[[WRITTEN:[^:]*]]: !llvm.ptr)

// What the columns cannot say about the table follows them: the seventh
// pointer describes it, and the unit passes it back unread.
// CHECK: %[[SEVENTH:.*]] = arith.index_cast %c6 : index to i64
// CHECK: %[[AT_TABLE:.*]] = llvm.getelementptr %[[OUT]][%[[SEVENTH]]]
// CHECK: %[[TABLE:.*]] = llvm.load %[[AT_TABLE]]

// The keys are handed over in words, in an array per call and not per row.
// CHECK: %[[KEYS:.*]] = llvm.alloca %c1_i64 x i64

// The loop carries nothing, unlike the one a global aggregation compiles
// to: what has been worked out so far is in the table.
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {

// The key is an i64 already and goes in as it is, and no key here admits a
// NULL, so the mask of them is the constant zero.
// CHECK: %[[KEY:.*]] = func.call @meld_load_field_i64(
// CHECK: %[[NULLS:.*]] = arith.constant 0 : i64
// CHECK: %[[AT_KEY:.*]] = llvm.getelementptr %[[KEYS]][%c0_i64{{[_0-9]*}}]
// CHECK: llvm.store %[[KEY]], %[[AT_KEY]] : i64, !llvm.ptr
// CHECK: %[[FOUND:.*]] = llvm.call @meld_group_slot(%[[TABLE]], %[[KEYS]], %[[NULLS]])
// CHECK: %[[SLOT:.*]] = arith.index_cast %[[FOUND]] : i64 to index

// The running total is read out of the group's slot, folded and written
// back where it was, so it is in the shape it will be answered in the
// whole time. A NULL is not a value and changes neither it nor the
// validity bit, which is where the flag saying a value has been seen is
// kept.
// CHECK: %[[TOTAL:.*]]:2 = func.call @meld_load_field_nullable_f64(%[[OUT]],
// CHECK: %[[SUM:.*]] = arith.addf %[[TOTAL]]#0
// CHECK: arith.select %[[NOT_NULL:[^,]*]], %[[SUM]], %[[TOTAL]]#0
// CHECK: arith.ori %{{.*}}, %[[NOT_NULL]]

// The table is sparse and the rows come out of the front of the buffers,
// so the runtime squeezes the slots it used down and says how many.
// CHECK: %[[ROWS:.*]] = llvm.call @meld_group_compact(%[[TABLE]])
// CHECK: llvm.store %[[ROWS]], %[[WRITTEN]] : i64, !llvm.ptr

// Nothing of the table itself is left in the unit.
// CHECK-NOT: scf.while
// CHECK-NOT: func.func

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
