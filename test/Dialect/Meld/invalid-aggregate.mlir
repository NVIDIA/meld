// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// The result is the keys followed by the measures, in that order.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.root names ["a", "b"] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    // expected-error @+1 {{'meld.aggregate' op expected the result to be the 1 key followed by the 1 measure, '!meld.relation<f64, i64>', got '!meld.relation<i64, f64>'}}
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64):
      meld.yield %v : f64
    } measures {
    ^bb0(%v: f64):
      %s = meld.measure all @sum(%v) : (f64) -> i64
      meld.yield %s : i64
    } : !meld.relation<i64, f64>
    meld.yield %agg : !meld.relation<i64, f64>
  }
}

// -----

// A field of the input is a grouping key, not a measure.
meld.plan version "0.99.0" {
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64):
      meld.yield
    } measures {
    ^bb0(%v: f64):
      // expected-error @+1 {{'meld.yield' op expected measure 0 to be the result of a meld.measure, got a field of the input}}
      meld.yield %v : f64
    } : !meld.relation<f64>
    meld.yield %agg : !meld.relation<f64>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64):
      meld.yield
    } measures {
    ^bb0(%v: f64):
      %one = meld.literal 1.000000e+00 : f64
      // expected-error @+1 {{'meld.yield' op expected measure 0 to be the result of a meld.measure, got the result of a meld.literal}}
      meld.yield %one : f64
    } : !meld.relation<f64>
    meld.yield %agg : !meld.relation<f64>
  }
}

// -----

// Both regions see the same input, so both take one argument per field.
meld.plan version "0.99.0" {
  meld.root names [] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    // expected-error @+1 {{'meld.aggregate' op expected region argument 0 to have the type of the input's field 0, 'f64', got 'i64'}}
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64):
      meld.yield
    } measures {
    ^bb0(%v: i64):
      meld.yield
    } : !meld.relation<>
    meld.yield %agg : !meld.relation<>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names [] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    // expected-error @+1 {{'meld.aggregate' op expected the region to take one argument per field of the input, got 2 arguments for 1 field}}
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64):
      meld.yield
    } measures {
    ^bb0(%v: f64, %w: f64):
      meld.yield
    } : !meld.relation<>
    meld.yield %agg : !meld.relation<>
  }
}
