// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

meld.plan version "0.99.0" {
  meld.root names [] {
    // expected-error @+1 {{expected a root to yield exactly one relation, got 0 values}}
    meld.yield
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x", "y"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    // expected-error @+1 {{expected a root to yield exactly one relation, got 2 values}}
    meld.yield %t, %t : !meld.relation<i32>, !meld.relation<i32>
  }
}

// -----

meld.plan version "0.99.0" {
  // expected-error @+1 {{expected one name per field of the yielded relation, got 2 names for 1 field}}
  meld.root names ["x", "y"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// -----

// A root belongs to a plan; on its own it names the output of nothing.
// expected-error @+1 {{expects parent op 'meld.plan'}}
meld.root names [] {
  meld.yield
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{expected a table name of at least one part}}
    %t = meld.named_table [] columns ["x"] : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{expected part 1 of the table name to be non-empty}}
    %t = meld.named_table ["tpch", ""] columns ["x"] : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{expected column 0 to have a non-empty name}}
    %t = meld.named_table ["t"] columns [""] : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x", "y"] {
    // expected-error @+1 {{column 'x' is named twice, so a reference to it by name would be ambiguous}}
    %t = meld.named_table ["t"] columns ["x", "x"] : !meld.relation<i32, i32>
    meld.yield %t : !meld.relation<i32, i32>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{expected one column name per field of the result, got 2 names for 1 field}}
    %t = meld.named_table ["t"] columns ["x", "y"] : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// -----

// One scan on both sides of a pairing. Which input a scan is, is where it
// stands among them, so this scan is two inputs and neither. Write it as
// a table paired with itself instead — two scans of the one table, which
// is what SQL says and what the two ends of a unit can both count.
meld.plan version "0.99.0" {
  meld.root names ["x", "y"] {
    // expected-error @+1 {{is read twice by one root}}
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %paired = meld.cross_join %t, %t : !meld.relation<i32>, !meld.relation<i32>
    meld.yield %paired : !meld.relation<i32, i32>
  }
}

// -----

// And the same scan reached through something, which is the shape a
// backend would otherwise meet after sharing a subtree rather than
// writing one twice.
meld.plan version "0.99.0" {
  meld.root names ["x", "y"] {
    // expected-error @+1 {{is read twice by one root}}
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %some = meld.project %t {
    ^bb0(%x: i32):
      meld.yield %x : i32
    } : !meld.relation<i32>
    %paired = meld.cross_join %some, %t : !meld.relation<i32>, !meld.relation<i32>
    meld.yield %paired : !meld.relation<i32, i32>
  }
}
