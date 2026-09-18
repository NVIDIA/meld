// RUN: meld-opt %s --meld-to-execution-unit --split-input-file --verify-diagnostics

// A function the lowering does not know is an error rather than a silently
// wrong answer.
meld.plan version "0.99.0" {
  meld.extension_urn @rounding "urn:rounding"
  meld.function @exotic in @rounding "bankers_round:fp64"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %p = meld.project %t {
    ^bb0(%x: f64):
      // expected-error @+1 {{no lowering for the function 'bankers_round:fp64'}}
      %rounded = meld.call @exotic(%x) : (f64) -> f64
      meld.yield %rounded : f64
    } : !meld.relation<f64>
    meld.yield %p : !meld.relation<f64>
  }
}

// -----

// Aggregation is not fused into a unit yet.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["total"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    // expected-error @+1 {{no lowering for this relational operation}}
    %total = meld.aggregate %t keys {
    ^bb0(%x: f64):
      meld.yield
    } measures {
    ^bb0(%x: f64):
      %sum = meld.measure all @sum(%x) : (f64) -> f64
      meld.yield %sum : f64
    } : !meld.relation<f64>
    meld.yield %total : !meld.relation<f64>
  }
}

// -----

// A narrowing cast can fail, and its failure behaviour is not something the
// lowering may assume away.
meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %p = meld.project %t {
    ^bb0(%x: f64):
      // expected-error @+1 {{no lowering for a cast from 'f64' to 'i64'}}
      %narrowed = meld.cast %x : f64 to i64 failure error
      meld.yield %narrowed : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}
