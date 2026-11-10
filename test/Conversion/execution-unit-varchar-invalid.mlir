// RUN: meld-opt %s --meld-to-execution-unit --split-input-file --verify-diagnostics

// A unit reads strings and does not yet write them, so none answers one,
// as a row or as a group's key.
meld.plan version "0.99.0" {
  // expected-error @+1 {{no lowering for a unit answering strings yet}}
  meld.root names ["s"] {
    %t = meld.named_table ["t"] columns ["s"] : !meld.relation<!meld.varchar>
    meld.yield %t : !meld.relation<!meld.varchar>
  }
}

// -----

meld.plan version "0.99.0" {
  // expected-error @+1 {{no lowering for a unit answering strings yet}}
  meld.root names ["s"] {
    %t = meld.named_table ["t"] columns ["s"] : !meld.relation<!meld.varchar>
    %groups = meld.aggregate %t keys {
    ^bb0(%s: !meld.varchar):
      meld.yield %s : !meld.varchar
    } measures {
    ^bb0(%s: !meld.varchar):
      meld.yield
    } : !meld.relation<!meld.varchar>
    meld.yield %groups : !meld.relation<!meld.varchar>
  }
}

// -----

// Strings compare with strings, and with nothing else.
meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.function @equal in @comparison "equal:any_any"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["s", "x"] : !meld.relation<!meld.varchar, i32>
    %f = meld.filter %t {
    ^bb0(%s: !meld.varchar, %x: i32):
      // expected-error @+1 {{'equal' of a string and something else}}
      %same = meld.call @equal(%s, %x) : (!meld.varchar, i32) -> i1
      meld.yield %same : i1
    }
    %p = meld.project %f {
    ^bb0(%s: !meld.varchar, %x: i32):
      meld.yield %x : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @add in @arithmetic "add:any_any"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["s"] : !meld.relation<!meld.varchar>
    %p = meld.project %t {
    ^bb0(%s: !meld.varchar):
      // expected-error @+1 {{no lowering for 'add' over strings}}
      %twice = meld.call @add(%s, %s) : (!meld.varchar, !meld.varchar) -> i32
      meld.yield %twice : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}
