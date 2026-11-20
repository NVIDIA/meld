// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// A sort by nothing is not an order: it names no comparison, so every
// arrangement of the rows satisfies it.
%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.sort %0 {
^bb0(%a: i32):
  // expected-error @+1 {{expected a sort to order by at least one key, got none}}
  meld.yield
} directions []

// -----

// Each key is compared its own way, so a key with no direction has no
// order and a direction with no key orders nothing.
%0 = meld.named_table ["t"] columns ["a", "b"] : !meld.relation<i32, f64>
// expected-error @+1 {{expected one direction per key, got 1 direction for 2 keys}}
%1 = meld.sort %0 {
^bb0(%a: i32, %b: f64):
  meld.yield %a, %b : i32, f64
} directions [asc_nulls_last]

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
// expected-error @+1 {{expected one direction per key, got 2 directions for 1 key}}
%1 = meld.sort %0 {
^bb0(%a: i32):
  meld.yield %a : i32
} directions [asc_nulls_last, desc_nulls_last]

// -----

// Substrait's UNSPECIFIED direction has no spelling here, and neither does
// its CLUSTERED: the first does not say which order it wants, and the
// second asks for equal rows to be next to each other without saying where
// they go.
%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.sort %0 {
^bb0(%a: i32):
  meld.yield %a : i32
// expected-error @+1 {{expected 'asc_nulls_first', 'asc_nulls_last', 'desc_nulls_first' or 'desc_nulls_last', got 'clustered'}}
} directions [clustered]

// -----

// Whether a key puts NULL first is said outright: NULL is neither greater
// nor smaller than a value, so it does not follow from the direction.
%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.sort %0 {
^bb0(%a: i32):
  meld.yield %a : i32
// expected-error @+1 {{expected 'asc_nulls_first', 'asc_nulls_last', 'desc_nulls_first' or 'desc_nulls_last', got 'asc'}}
} directions [asc]

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
// expected-error @+1 {{expected a region with one block, taking one argument per field of the input}}
%1 = meld.sort %0 { } directions [asc_nulls_last]

// -----

// A key is a value of a row, so a relation is not one.
%0 = "meld.named_table"() <{columns = ["a"], table = ["t"]}>
    : () -> !meld.relation<i32>
%1 = "meld.sort"(%0) <{directions = [#meld.sort_direction<asc_nulls_last>]}> ({
^bb0(%a: i32):
  // expected-error @+1 {{expected key 0 to be a scalar value, optionally nullable, got '!meld.relation<i32>'}}
  "meld.yield"(%0) : (!meld.relation<i32>) -> ()
}) : (!meld.relation<i32>) -> !meld.relation<i32>

// -----

// The custom syntax cannot state a mismatch, so these use the generic form.
%0 = "meld.named_table"() <{columns = ["a", "b"], table = ["t"]}>
    : () -> !meld.relation<i32, f64>
// expected-error @+1 {{expected the region to take one argument per field of the input, got 1 argument for 2 fields}}
%1 = "meld.sort"(%0) <{directions = [#meld.sort_direction<asc_nulls_last>]}> ({
^bb0(%a: i32):
  "meld.yield"(%a) : (i32) -> ()
}) : (!meld.relation<i32, f64>) -> !meld.relation<i32, f64>

// -----

// A sort rearranges rows, not fields.
%0 = "meld.named_table"() <{columns = ["a"], table = ["t"]}>
    : () -> !meld.relation<i32>
// expected-error @+1 {{requires the same type for all operands and results}}
%1 = "meld.sort"(%0) <{directions = [#meld.sort_direction<asc_nulls_last>]}> ({
^bb0(%a: i32):
  "meld.yield"(%a) : (i32) -> ()
}) : (!meld.relation<i32>) -> !meld.relation<f64>
