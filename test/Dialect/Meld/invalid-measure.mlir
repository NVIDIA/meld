// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// An aggregate function stands only where the operation around it says an
// aggregation happens.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    %p = meld.project %t {
    ^bb0(%v: f64):
      // expected-error @+1 {{'meld.measure' op expected to stand directly in the measures region of a meld.aggregate}}
      %s = meld.measure all @sum(%v) : (f64) -> f64
      meld.yield %s : f64
    } : !meld.relation<f64>
    meld.yield %p : !meld.relation<f64>
  }
}

// -----

// The keys region is not the measures region.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64):
      // expected-error @+1 {{'meld.measure' op expected to stand directly in the measures region of a meld.aggregate}}
      %s = meld.measure all @sum(%v) : (f64) -> f64
      meld.yield %s : f64
    } measures {
    ^bb0(%v: f64):
      meld.yield
    } : !meld.relation<f64>
    meld.yield %agg : !meld.relation<f64>
  }
}

// -----

// Nor is a region nested inside the measures region, where the aggregation
// the measure belongs to would no longer be the one written down.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["v", "keep"]
        : !meld.relation<f64, i1>
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64, %keep: i1):
      meld.yield
    } measures {
    ^bb0(%v: f64, %keep: i1):
      %total = meld.measure all @sum(%v) : (f64) -> f64
      %picked = meld.if_then {
        meld.yield %keep : i1
      } then {
        // expected-error @+1 {{'meld.measure' op expected to stand directly in the measures region of a meld.aggregate}}
        %s = meld.measure all @sum(%v) : (f64) -> f64
        meld.yield %s : f64
      } else {
        %zero = meld.literal 0.000000e+00 : f64
        meld.yield %zero : f64
      }
      meld.yield %total : f64
    } : !meld.relation<f64>
    meld.yield %agg : !meld.relation<f64>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64):
      meld.yield
    } measures {
    ^bb0(%v: f64):
      %s = meld.measure all @sum(%v) : (f64) -> f64
      // expected-error @+1 {{'meld.measure' op expected argument 0 not to be another measure; an aggregate of an aggregate is a second meld.aggregate}}
      %m = meld.measure all @sum(%s) : (f64) -> f64
      meld.yield %m : f64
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
      // expected-error @+1 {{'meld.measure' op 'sum' does not name a meld.function}}
      %s = meld.measure all @sum(%v) : (f64) -> f64
      meld.yield %s : f64
    } : !meld.relation<f64>
    meld.yield %agg : !meld.relation<f64>
  }
}

// -----

// Substrait's UNSPECIFIED invocation, which stands for ALL, has no spelling
// here: whether duplicates are counted is written, not defaulted.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64):
      meld.yield
    } measures {
    ^bb0(%v: f64):
      // expected-error @+1 {{expected 'all' or 'distinct', got 'unspecified'}}
      %s = meld.measure unspecified @sum(%v) : (f64) -> f64
      meld.yield %s : f64
    } : !meld.relation<f64>
    meld.yield %agg : !meld.relation<f64>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.root names ["a"] {
    %t = meld.named_table ["t"] columns ["v"] : !meld.relation<f64>
    %agg = meld.aggregate %t keys {
    ^bb0(%v: f64):
      meld.yield
    } measures {
    ^bb0(%v: f64):
      // expected-error @+1 {{'meld.measure' op expected option 'error_policy' to state at least one preference}}
      %s = meld.measure all @sum(%v) options {error_policy = []}
          : (f64) -> f64
      meld.yield %s : f64
    } : !meld.relation<f64>
    meld.yield %agg : !meld.relation<f64>
  }
}
