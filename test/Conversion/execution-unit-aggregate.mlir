// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// An aggregating root compiles to one function, like any other. It runs
// over a chunk and leaves one row of running totals behind, which keeps the
// chunks independent; the runtime folds those rows together.

// The fold is a function of its own, named for the aggregate and the type
// it runs in. What it takes is the state the loop carries — a running
// value and whether a row has been seen — and what the row brings to it: a
// value, and whether the row counts toward the measure.
// CHECK-LABEL: func.func private @meld_fold_sum_f64
// CHECK-SAME: (%[[TOTAL:[^:]*]]: f64, %[[SEEN:[^:]*]]: i1,
// CHECK-SAME: %[[VALUE:[^:]*]]: f64, %[[COUNTS:[^:]*]]: i1) -> (f64, i1)

// A NULL is not a value: it changes neither the total nor the flag.
// CHECK: %[[SUM:.*]] = arith.addf %[[TOTAL]], %[[VALUE]] : f64
// CHECK: %[[KEPT:.*]] = arith.select %[[COUNTS]], %[[SUM]], %[[TOTAL]] : f64
// CHECK: %[[EVER:.*]] = arith.ori %[[SEEN]], %[[COUNTS]] : i1
// CHECK: return %[[KEPT]], %[[EVER]]

// CHECK-LABEL: func.func @meld_unit_0(
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[WRITTEN:[^:]*]]: !llvm.ptr)

// The running value and the flag saying whether a row has been seen are
// what the loop carries, in place of a row to write next. What the loop
// does with a row is read it, come to whether it counts, and call.
// CHECK: scf.for %{{[^ ]*}} = %{{[^ ]*}} to %{{[^ ]*}} step %{{[^ ]*}}
// CHECK-SAME: iter_args(%[[RUNNING:[^ ]*]] = %{{[^,]*}},
// CHECK-SAME: %[[SO_FAR:[^ ]*]] = %{{[^)]*}}) -> (f64, i1)
// CHECK: %[[READ:.*]]:2 = func.call @meld_load_field_nullable_f64
// CHECK: %[[NOT_NULL:.*]] = arith.xori %[[READ]]#1, %{{.*}} : i1
// CHECK: %[[FOLDED:.*]]:2 = func.call @meld_fold_sum_f64(%[[RUNNING]], %[[SO_FAR]], %[[READ]]#0, %[[NOT_NULL]])
// CHECK: scf.yield %[[FOLDED]]#0, %[[FOLDED]]#1

// One row comes out, whatever the chunk held. A constant's name carries its
// value, so `%c1_i64` is how the row count being one is read off.
// CHECK: llvm.store %c1_i64{{[0-9_]*}}, %[[WRITTEN]] : i64, !llvm.ptr

// And that is the whole of it: no second unit to combine the rows.
// CHECK-NOT: func.func @meld_unit

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["total"] {
    %t = meld.named_table ["t"] columns ["x"]
        : !meld.relation<!meld.nullable<f64>>
    %total = meld.aggregate %t keys {
    ^bb0(%x: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%x: !meld.nullable<f64>):
      %sum = meld.measure all @sum(%x)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %sum : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>
    meld.yield %total : !meld.relation<!meld.nullable<f64>>
  }
}
