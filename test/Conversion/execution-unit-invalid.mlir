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

// Grouping is not lowered yet: one running total per group needs somewhere
// to keep the groups, which a loop's carried state is not.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["key", "total"] {
    %t = meld.named_table ["t"] columns ["k", "x"] : !meld.relation<i64, f64>
    // expected-error @+1 {{no lowering for a grouped aggregation yet}}
    %total = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: f64):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: f64):
      %sum = meld.measure all @sum(%x) : (f64) -> f64
      meld.yield %sum : f64
    } : !meld.relation<i64, f64>
    meld.yield %total : !meld.relation<i64, f64>
  }
}

// -----

// Nor is DISTINCT: telling duplicates apart needs the same.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["customers"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %total = meld.aggregate %t keys {
    ^bb0(%x: f64):
      meld.yield
    } measures {
    ^bb0(%x: f64):
      // expected-error @+1 {{no lowering for a distinct aggregate yet}}
      %count = meld.measure distinct @count(%x) : (f64) -> i64
      meld.yield %count : i64
    } : !meld.relation<i64>
    meld.yield %total : !meld.relation<i64>
  }
}

// -----

// An aggregate function the lowering does not know.
meld.plan version "0.99.0" {
  meld.extension_urn @statistics "urn:statistics"
  meld.function @median in @statistics "median:fp64"

  meld.root names ["middle"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %total = meld.aggregate %t keys {
    ^bb0(%x: f64):
      meld.yield
    } measures {
    ^bb0(%x: f64):
      // expected-error @+1 {{no lowering for the aggregate function 'median:fp64'}}
      %middle = meld.measure all @median(%x) : (f64) -> f64
      meld.yield %middle : f64
    } : !meld.relation<f64>
    meld.yield %total : !meld.relation<f64>
  }
}

// -----

// Only COUNT is over the rows themselves. The others are over a value, and
// there is nothing for them to accumulate without one.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["total"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<f64>
    %total = meld.aggregate %t keys {
    ^bb0(%x: f64):
      meld.yield
    } measures {
    ^bb0(%x: f64):
      // expected-error @+1 {{'sum' has nothing to aggregate}}
      %sum = meld.measure all @sum() : () -> f64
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
