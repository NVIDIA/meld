// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// A nullable column is a payload and a flag. Arrow leaves out a validity
// bitmap when nothing in the column is NULL, so the flag has to allow for
// the pointer being absent.

// CHECK-LABEL: func.func @meld_unit_0
// CHECK: %[[NONE:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK: %[[ABSENT:.*]] = llvm.icmp "eq" %{{.*}}, %[[NONE]]
// CHECK: %[[IS_NULL:.*]] = scf.if %[[ABSENT]] -> (i1) {
// CHECK:   %[[FALSE:.*]] = arith.constant false
// CHECK:   scf.yield %[[FALSE]]
// CHECK: } else {
// The bit says valid, so the flag is its negation.
// CHECK:   %[[VALID:.*]] = arith.trunci
// CHECK:   %[[NEGATED:.*]] = arith.xori %[[VALID]]
// CHECK:   scf.yield %[[NEGATED]]
// CHECK: }

// A NULL condition drops the row, so the guard is the payload and the flag
// together, not the payload alone.
// CHECK: %[[NOT_NULL:.*]] = arith.xori %[[IS_NULL]]
// CHECK: %[[KEEP:.*]] = arith.andi %{{.*}}, %[[NOT_NULL]]
// CHECK: scf.if %[[KEEP]]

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
