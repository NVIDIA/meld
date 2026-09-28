// RUN: meld-opt %s --meld-to-execution-unit=target=gpu | FileCheck %s

// A GPU lane accumulates over its own rows and leaves the totals as a row,
// exactly as a CPU chunk does. What lets chunks run at once is what lets
// lanes run at once: the runtime folds the rows they leave, however many
// threads left them.

// A lane's validity bit shares a byte with seven rows other lanes may be
// writing, so setting it is one atomic step on the word around it rather
// than a read and a write of the byte.
// CHECK-LABEL: func.func private @meld_store_bit
// CHECK: llvm.atomicrmw _or

// CHECK-LABEL: func.func private @meld_claim_row
// CHECK: llvm.atomicrmw add

// CHECK-LABEL: func.func private @meld_thread_rows
// CHECK: nvvm.read.ptx.sreg.tid.x

// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64,
// CHECK-SAME: %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr,
// CHECK-SAME: %[[WRITTEN:[^:]*]]: !llvm.ptr)

// CHECK: call @meld_thread_rows

// The running totals are the loop's, one lane's worth: a sum and whether it
// has seen a row, which is how a sum of nothing stays NULL.
// CHECK: %[[TOTALS:.*]]:2 = scf.for
// CHECK-SAME: iter_args({{.*}}) -> (i64, i1)

// One row per lane, at the index the lane claimed. Claiming it is also how
// it is counted, so nothing stores the count.
// CHECK: func.call @meld_claim_row(%[[WRITTEN]])
// CHECK-NOT: llvm.store %{{.*}}, %[[WRITTEN]]

// And that is the whole of it: no second unit to combine the rows.
// CHECK-NOT: func.func @meld_unit

meld.plan version "0.99.0" {
  meld.extension_urn @u "https://example.com/functions_arithmetic.yaml"
  meld.function @sum_i64 in @u "sum:i64"

  meld.root names ["total"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i64>
    %a = meld.aggregate %t keys {
    ^bb0(%x: i64):
      meld.yield
    } measures {
    ^bb0(%x: i64):
      %s = meld.measure all @sum_i64(%x) : (i64) -> !meld.nullable<i64>
      meld.yield %s : !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>>
    meld.yield %a : !meld.relation<!meld.nullable<i64>>
  }
}
