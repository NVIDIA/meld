// RUN: meld-opt %s --meld-to-execution-unit=target=gpu --split-input-file \
// RUN:   --verify-diagnostics

// The same plan compiles for a CPU. A GPU has every lane folding into the
// one table at once, so a measure is folded with a single atomic on the
// group's slot, and the narrowest a card has one for is a 32-bit word.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @max_small in @arithmetic "max:i16"

  meld.root names ["key", "largest"] {
    %t = meld.named_table ["t"] columns ["k", "x"] : !meld.relation<i64, i16>
    %grouped = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: i16):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: i16):
      // expected-error @+1 {{no lowering on a GPU for a grouped 'max' answering in fewer than 32 bits}}
      %largest = meld.measure all @max_small(%x) : (i16) -> !meld.nullable<i16>
      meld.yield %largest : !meld.nullable<i16>
    } : !meld.relation<i64, !meld.nullable<i16>>
    meld.yield %grouped : !meld.relation<i64, !meld.nullable<i16>>
  }
}

// -----

// A group's 128-bit total is two words, and the cards Meld targets fold
// into at most one with a single atomic.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:dec"

  meld.root names ["key", "total"] {
    %t = meld.named_table ["t"] columns ["k", "x"]
        : !meld.relation<i64, !meld.decimal<15, 2>>
    %total = meld.aggregate %t keys {
    ^bb0(%k: i64, %x: !meld.decimal<15, 2>):
      meld.yield %k : i64
    } measures {
    ^bb0(%k: i64, %x: !meld.decimal<15, 2>):
      // expected-error @+1 {{no lowering on a GPU for a grouped 'sum' answering in more than 64 bits}}
      %sum = meld.measure all @sum(%x)
          : (!meld.decimal<15, 2>) -> !meld.nullable<!meld.decimal<38, 2>>
      meld.yield %sum : !meld.nullable<!meld.decimal<38, 2>>
    } : !meld.relation<i64, !meld.nullable<!meld.decimal<38, 2>>>
    meld.yield %total : !meld.relation<i64, !meld.nullable<!meld.decimal<38, 2>>>
  }
}
