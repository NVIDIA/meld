// RUN: meld-opt %s --meld-to-execution-unit=target=gpu --split-input-file \
// RUN:   --verify-diagnostics

// The same plan compiles for a CPU. A GPU has every lane reaching into the
// one table at once, and claiming a slot there is not the plain store a
// chunk to itself makes of it: two lanes would claim the same slot for
// different groups. It waits for the atomic claim.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["key", "total"] {
    %t = meld.named_table ["t"] columns ["k", "x"] : !meld.relation<i64, f64>
    // expected-error @+1 {{no lowering for a grouped aggregation on a GPU yet}}
    %total = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: f64):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: f64):
      %sum = meld.measure all @sum(%x) : (f64) -> !meld.nullable<f64>
      meld.yield %sum : !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>>
    meld.yield %total : !meld.relation<i64, !meld.nullable<f64>>
  }
}
