// RUN: meld-opt %s --meld-to-execution-unit=target=gpu | FileCheck %s

// The same root as execution-unit.mlir, compiled for a GPU. The loop body is
// the same code; what differs is which rows a thread runs and how it claims
// the row it writes.

// Claiming a row and counting it are the same act, which is a function of
// its own like the rest of what a unit does to a buffer.
// CHECK-LABEL: func.func private @meld_claim_row
// CHECK: %[[CLAIMED:.*]] = llvm.atomicrmw add %{{.*}}, %{{.*}} monotonic
// CHECK: arith.index_cast %[[CLAIMED]] : i64 to index

// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%[[START:.*]]: i64, %[[STRIDE:.*]]: i64, %[[ROWS:.*]]: i64,
// CHECK-SAME: %[[IN:.*]]: !llvm.ptr, %[[OUT:.*]]: !llvm.ptr,
// CHECK-SAME: %[[WRITTEN:.*]]: !llvm.ptr)

// A lane is told where in the grid it is rather than which rows to run, and
// works the rest out: it starts at its own index past `start` and steps by
// `stride` lanes at a time.
// CHECK-DAG: %[[TID:.*]] = nvvm.read.ptx.sreg.tid.x
// CHECK-DAG: %[[CTAID:.*]] = nvvm.read.ptx.sreg.ctaid.x
// CHECK-DAG: %[[NTID:.*]] = nvvm.read.ptx.sreg.ntid.x
// CHECK-DAG: %[[NCTAID:.*]] = nvvm.read.ptx.sreg.nctaid.x

// CHECK: %[[FIRST:.*]] = arith.addi %[[START]], %{{.*}} : i64
// CHECK: %[[STEP64:.*]] = arith.muli %[[STRIDE]], %{{.*}} : i64

// CHECK-DAG: %[[LOWER:.*]] = arith.index_cast %[[FIRST]]
// CHECK-DAG: %[[UPPER:.*]] = arith.index_cast %[[ROWS]]
// CHECK-DAG: %[[STEP:.*]] = arith.index_cast %[[STEP64]]

// The loop carries nothing: every lane shares the output, so there is no
// running position for one of them to hold.
// CHECK: scf.for %[[ROW:.*]] = %[[LOWER]] to %[[UPPER]] step %[[STEP]] {

// CHECK: %[[VALUE:.*]] = llvm.load %{{.*}} : !llvm.ptr -> i64

// The lane claims the row it is about to write.
// CHECK: %[[POS:.*]] = func.call @meld_claim_row(%[[WRITTEN]])
// CHECK: llvm.store %[[VALUE]]

// So nothing writes the count at the end; the atomic left it behind.
// CHECK-NOT: llvm.store %{{.*}}, %[[WRITTEN]]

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
