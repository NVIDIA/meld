// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// The table compares a key by its bits, so two keys that are to count as
// one value have to reach it spelled the same way. Floating-point equality
// disagrees with grouping twice over: a NaN is not even itself, and -0.0
// and 0.0 are one value though their bits differ. The unit settles both
// before handing the key over, which is work only it can do — by the time
// the key is a word, what it means is gone.

// CHECK-LABEL: func.func @meld_unit_0(
// CHECK: %[[KEY:.*]] = func.call @meld_load_payload_f64(
// CHECK: %[[IS_NAN:.*]] = arith.cmpf uno, %[[KEY]], %[[KEY]] : f64
// CHECK: %[[QUIET:.*]] = arith.constant 0x7FF8000000000000 : f64
// CHECK: %[[SIGNLESS:.*]] = arith.addf %[[KEY]], %{{.*}} : f64
// CHECK: %[[CANONICAL:.*]] = arith.select %[[IS_NAN]], %[[QUIET]], %[[SIGNLESS]]
// CHECK: %[[WORD:.*]] = arith.bitcast %[[CANONICAL]] : f64 to i64
// CHECK: llvm.store %[[WORD]], %{{.*}} : i64, !llvm.ptr
// CHECK: llvm.call @meld_group_slot(

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["key", "rows"] {
    %t = meld.named_table ["t"] columns ["k"] : !meld.relation<f64>

    %grouped = meld.aggregate %t keys {
    ^bb0(%k: f64):
      meld.yield %k : f64
    } measures {
    ^bb0(%k: f64):
      %rows = meld.measure all @count(%k) : (f64) -> i64
      meld.yield %rows : i64
    } : !meld.relation<f64, i64>

    meld.yield %grouped : !meld.relation<f64, i64>
  }
}
