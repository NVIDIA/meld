// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// A root becomes one function over rows. `start` and `stride` are what let
// the same body serve a CPU thread and a GPU lane, and they go straight into
// the loop bounds.

// A column that admits no NULL is a load and nothing more: no validity
// pointer is read, and there is no second result to carry a flag in, so
// reading the field is reading the payload and the two are one function.
// One function reads every i64 column of every unit, the column it reads
// being an argument like the row; writing one is the mirror of it.
// CHECK-LABEL: func.func private @meld_store_field_i64
// CHECK-SAME: (%{{.*}}: !llvm.ptr, %{{.*}}: index, %{{.*}}: index, %[[STORED:[^:]*]]: i64)
// CHECK: %[[SLOT:.*]] = llvm.getelementptr %{{.*}} -> !llvm.ptr, i64
// CHECK: llvm.store %[[STORED]], %[[SLOT]]

// CHECK-LABEL: func.func private @meld_load_payload_i64
// CHECK-SAME: (%{{.*}}: !llvm.ptr, %{{.*}}: index, %{{.*}}: index) -> i64
// CHECK: %[[VALUES:.*]] = llvm.load
// CHECK: %[[ELEMENT:.*]] = llvm.getelementptr %[[VALUES]]
// CHECK-SAME: -> !llvm.ptr, i64
// CHECK: %[[VALUE:.*]] = llvm.load %[[ELEMENT]] : !llvm.ptr -> i64
// CHECK: return %[[VALUE]]

// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%[[START:.*]]: i64, %[[STRIDE:.*]]: i64, %[[ROWS:.*]]: i64,
// CHECK-SAME: %[[IN:.*]]: !llvm.ptr, %[[OUT:.*]]: !llvm.ptr,
// CHECK-SAME: %[[WRITTEN:.*]]: !llvm.ptr)

// CHECK-DAG: %[[LOWER:.*]] = arith.index_cast %[[START]]
// CHECK-DAG: %[[UPPER:.*]] = arith.index_cast %[[ROWS]]
// CHECK-DAG: %[[STEP:.*]] = arith.index_cast %[[STRIDE]]

// The loop carries the output row to write next, which is also the count of
// rows written once the loop is done.
// CHECK: %[[COUNT:.*]] = scf.for %[[ROW:.*]] = %[[LOWER]] to %[[UPPER]]
// CHECK-SAME: step %[[STEP]] iter_args(%[[POS:.*]] = %{{.*}}) -> (index)

// CHECK: %[[VALUE:.*]] = func.call @meld_load_payload_i64(%[[IN]], %{{.*}}, %[[ROW]])

// Nothing filters, so the row is stored where the loop says, with no
// condition around it.
// CHECK-NOT: scf.if
// CHECK: func.call @meld_store_field_i64(%[[OUT]], %{{.*}}, %[[POS]], %[[VALUE]])
// CHECK: %[[NEXT:.*]] = arith.addi %[[POS]], %{{.*}}
// CHECK: scf.yield %[[NEXT]]

// CHECK: %[[TOTAL:.*]] = arith.index_cast %[[COUNT]] : index to i64
// CHECK: llvm.store %[[TOTAL]], %[[WRITTEN]]

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i64>
    %p = meld.project %t {
    ^bb0(%x: i64):
      meld.yield %x : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}

// The plan itself is gone: what is left is the code that runs it.
// CHECK-NOT: meld.plan
