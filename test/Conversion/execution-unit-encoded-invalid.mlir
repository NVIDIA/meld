// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit --split-input-file --verify-diagnostics

codec.scheme @data : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %data = codec.raw %column node 0 : !codec.strided<i32>
  codec.channels %data : !codec.compact<i32>
}

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{names a scheme for column 'y', which the scan does not read}}
    %t = meld.named_table ["t"] columns ["x"] {codec.schemes = {y = @data}}
        : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{reads column 'x' through @missing, which is not a codec.scheme of the module}}
    %t = meld.named_table ["t"] columns ["x"] {codec.schemes = {x = @missing}}
        : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// -----

codec.scheme @wide : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %data = codec.raw %column node 0 : !codec.strided<i64>
  codec.channels %data : !codec.compact<i64>
}

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{reads column 'x' as '!meld.date', which @wide of 'i64' does not decode to}}
    %t = meld.named_table ["t"] columns ["x"] {codec.schemes = {x = @wide}}
        : !meld.relation<!meld.date>
    meld.yield %t : !meld.relation<!meld.date>
  }
}

// -----

codec.scheme @data : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %data = codec.raw %column node 0 : !codec.strided<i32>
  codec.channels %data : !codec.compact<i32>
}

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{reads column 'x' as '!meld.nullable<f64>', which @data of 'i32' does not decode to}}
    %t = meld.named_table ["t"] columns ["x"] {codec.schemes = {x = @data}}
        : !meld.relation<!meld.nullable<f64>>
    meld.yield %t : !meld.relation<!meld.nullable<f64>>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{'codec.schemes' names column 'x' a scheme by symbol, not "data"}}
    %t = meld.named_table ["t"] columns ["x"] {codec.schemes = {x = "data"}}
        : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{'codec.schemes' is a dictionary from column names to schemes}}
    %t = meld.named_table ["t"] columns ["x"] {codec.schemes = [@data]}
        : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    // expected-error @+1 {{has no attribute 'codec.scheme' of the codec dialect}}
    %t = meld.named_table ["t"] columns ["x"] {codec.scheme = {x = @data}}
        : !meld.relation<i32>
    meld.yield %t : !meld.relation<i32>
  }
}
