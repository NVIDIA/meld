// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.filter %0 {
^bb0(%a: i32):
  %c = meld.literal 3 : i64
  // expected-error @+1 {{expected a condition of type i1 or !meld.nullable<i1>, got 'i64'}}
  meld.yield %c : i64
}

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.filter %0 {
^bb0(%a: i32):
  %c = meld.literal true
  // expected-error @+1 {{expected a filter to yield exactly one condition, got 2 values}}
  meld.yield %c, %c : i1, i1
}

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.filter %0 {
^bb0(%a: i32):
  // expected-error @+1 {{expected a filter to yield exactly one condition, got 0 values}}
  meld.yield
}

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
// expected-error @+1 {{expects a non-empty block}}
%1 = meld.filter %0 {
^bb0(%a: i32):
}

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
// expected-error @+1 {{expected a region with one block, taking one argument per field of the input}}
%1 = meld.filter %0 { }

// -----

// A block argument stands for a field, so it has to be a field's type.
%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
// expected-error @+1 {{field 0 must be a scalar type, optionally nullable, got '!meld.relation<i32>'}}
%1 = meld.filter %0 {
^bb0(%a: !meld.relation<i32>):
  %c = meld.literal true
  meld.yield %c : i1
}

// -----

// The custom syntax cannot state a mismatch, so these use the generic form.
%0 = "meld.named_table"() <{columns = ["a", "b"], table = ["t"]}>
    : () -> !meld.relation<i32, f64>
// expected-error @+1 {{expected the region to take one argument per field of the input, got 1 argument for 2 fields}}
%1 = "meld.filter"(%0) ({
^bb0(%a: i32):
  %c = "meld.literal"() <{value = true}> : () -> i1
  "meld.yield"(%c) : (i1) -> ()
}) : (!meld.relation<i32, f64>) -> !meld.relation<i32, f64>

// -----

%0 = "meld.named_table"() <{columns = ["a", "b"], table = ["t"]}>
    : () -> !meld.relation<i32, f64>
// expected-error @+1 {{expected region argument 1 to have the type of the input's field 1, 'f64', got 'i64'}}
%1 = "meld.filter"(%0) ({
^bb0(%a: i32, %b: i64):
  %c = "meld.literal"() <{value = true}> : () -> i1
  "meld.yield"(%c) : (i1) -> ()
}) : (!meld.relation<i32, f64>) -> !meld.relation<i32, f64>

// -----

// A filter drops rows, not fields.
%0 = "meld.named_table"() <{columns = ["a"], table = ["t"]}>
    : () -> !meld.relation<i32>
// expected-error @+1 {{requires the same type for all operands and results}}
%1 = "meld.filter"(%0) ({
^bb0(%a: i32):
  %c = "meld.literal"() <{value = true}> : () -> i1
  "meld.yield"(%c) : (i1) -> ()
}) : (!meld.relation<i32>) -> !meld.relation<f64>
