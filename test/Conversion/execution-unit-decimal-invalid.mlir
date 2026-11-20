// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit --split-input-file --verify-diagnostics

// A decimal meets another decimal only. Which way a decimal and a float
// meet is a choice the plan makes with a cast.
meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.function @lt in @comparison "lt:any_any"

  meld.root names ["x", "y"] {
    %t = meld.named_table ["t"] columns ["x", "y"] : !meld.relation<!meld.decimal<15, 2>, f64>
    %f = meld.filter %t {
    ^bb0(%x: !meld.decimal<15, 2>, %y: f64):
      // expected-error @+1 {{'lt' of a decimal and something else: the plan casts one of them}}
      %less = meld.call @lt(%x, %y) : (!meld.decimal<15, 2>, f64) -> i1
      meld.yield %less : i1
    }
    meld.yield %f : !meld.relation<!meld.decimal<15, 2>, f64>
  }
}

// -----

// A product of scales 2 and 2 has four digits after the point, and a
// result of scale 2 would have to round two of them away.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @multiply in @arithmetic "multiply:dec_dec"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<!meld.decimal<15, 2>>
    %p = meld.project %t {
    ^bb0(%x: !meld.decimal<15, 2>):
      // expected-error @+1 {{'multiply' of decimals to a scale of 2 drops digits of the product's scale of 4}}
      %square = meld.call @multiply(%x, %x)
          : (!meld.decimal<15, 2>, !meld.decimal<15, 2>) -> !meld.decimal<30, 2>
      meld.yield %square : !meld.decimal<30, 2>
    } : !meld.relation<!meld.decimal<30, 2>>
    meld.yield %p : !meld.relation<!meld.decimal<30, 2>>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @add in @arithmetic "add:dec_dec"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<!meld.decimal<15, 2>>
    %p = meld.project %t {
    ^bb0(%x: !meld.decimal<15, 2>):
      // expected-error @+1 {{'add' of a decimal of scale 2 to a scale of 1 drops digits}}
      %twice = meld.call @add(%x, %x)
          : (!meld.decimal<15, 2>, !meld.decimal<15, 2>) -> !meld.decimal<16, 1>
      meld.yield %twice : !meld.decimal<16, 1>
    } : !meld.relation<!meld.decimal<16, 1>>
    meld.yield %p : !meld.relation<!meld.decimal<16, 1>>
  }
}

// -----

// A quotient of decimals has as many digits as the plan asks for, and
// rounding them is not yet lowered. DuckDB divides decimals as doubles.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @divide in @arithmetic "divide:dec_dec"

  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<!meld.decimal<15, 2>>
    %p = meld.project %t {
    ^bb0(%x: !meld.decimal<15, 2>):
      // expected-error @+1 {{no lowering for 'divide' over decimals}}
      %one = meld.call @divide(%x, %x)
          : (!meld.decimal<15, 2>, !meld.decimal<15, 2>) -> !meld.decimal<15, 2>
      meld.yield %one : !meld.decimal<15, 2>
    } : !meld.relation<!meld.decimal<15, 2>>
    meld.yield %p : !meld.relation<!meld.decimal<15, 2>>
  }
}

// -----

// A coarser scale rounds, and a cast that rounds is not yet lowered.
meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<!meld.decimal<15, 2>>
    %p = meld.project %t {
    ^bb0(%x: !meld.decimal<15, 2>):
      // expected-error @+1 {{no lowering for a cast from '!meld.decimal<15, 2>' to '!meld.decimal<15, 1>'}}
      %coarser = meld.cast %x : !meld.decimal<15, 2> to !meld.decimal<15, 1> failure error
      meld.yield %coarser : !meld.decimal<15, 1>
    } : !meld.relation<!meld.decimal<15, 1>>
    meld.yield %p : !meld.relation<!meld.decimal<15, 1>>
  }
}

// -----

// An i64 has 19 digits, and 13 whole digits do not hold every one of them.
// Such a cast is lowered, with a check, only where it fails with an error;
// one that answers NULL instead is refused.
meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i64>
    %p = meld.project %t {
    ^bb0(%x: i64):
      // expected-error @+1 {{no lowering for a cast from 'i64' to '!meld.nullable<!meld.decimal<15, 2>>'}}
      %fixed = meld.cast %x : i64 to !meld.nullable<!meld.decimal<15, 2>> failure return_null
      meld.yield %fixed : !meld.nullable<!meld.decimal<15, 2>>
    } : !meld.relation<!meld.nullable<!meld.decimal<15, 2>>>
    meld.yield %p : !meld.relation<!meld.nullable<!meld.decimal<15, 2>>>
  }
}

// -----

// A group key is handed to the runtime as a word.
meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<!meld.decimal<38, 2>>
    // expected-error @+1 {{no lowering for a group key of '!meld.decimal<38, 2>', which is wider than 64 bits}}
    %groups = meld.aggregate %t keys {
    ^bb0(%x: !meld.decimal<38, 2>):
      meld.yield %x : !meld.decimal<38, 2>
    } measures {
    ^bb0(%x: !meld.decimal<38, 2>):
      meld.yield
    } : !meld.relation<!meld.decimal<38, 2>>
    meld.yield %groups : !meld.relation<!meld.decimal<38, 2>>
  }
}
