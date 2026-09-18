// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// An aggregating root compiles to one function, like any other. It runs
// over a chunk and leaves one row of running totals behind, which keeps the
// chunks independent; the runtime folds those rows together.

// CHECK-LABEL: func.func @meld_unit_0(
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[WRITTEN:[^:]*]]: !llvm.ptr)

// The running value and the flag saying whether a row has been seen are
// what the loop carries, in place of a row to write next.
// CHECK: scf.for %{{[^ ]*}} = %{{[^ ]*}} to %{{[^ ]*}} step %{{[^ ]*}}
// CHECK-SAME: iter_args(%[[TOTAL:[^ ]*]] = %{{[^,]*}},
// CHECK-SAME: %[[SEEN:[^ ]*]] = %{{[^)]*}}) -> (f64, i1)

// A NULL is not a value: it changes neither the total nor the flag.
// CHECK: %[[SUM:.*]] = arith.addf %[[TOTAL]]
// CHECK: arith.select %[[NOT_NULL:[^,]*]], %[[SUM]], %[[TOTAL]]
// CHECK: arith.ori %[[SEEN]], %[[NOT_NULL]]

// One row comes out, whatever the chunk held. A constant's name carries its
// value, so `%c1_i64` is how the row count being one is read off.
// CHECK: llvm.store %c1_i64{{[0-9_]*}}, %[[WRITTEN]] : i64, !llvm.ptr

// And that is the whole of it: no second function to combine the rows.
// CHECK-NOT: func.func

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
