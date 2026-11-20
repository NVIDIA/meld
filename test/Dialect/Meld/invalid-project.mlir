// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.project %0 {
^bb0(%a: i32):
  // expected-error @+1 {{expected one value per field of the result, got 1 value for 2 fields}}
  meld.yield %a : i32
} : !meld.relation<i32, i32>

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.project %0 {
^bb0(%a: i32):
  // expected-error @+1 {{expected value 0 to have the type of the result's field 0, 'f64', got 'i32'}}
  meld.yield %a : i32
} : !meld.relation<f64>

// -----

// A project yields the whole output row, so a missing value is an error and
// not an implicit pass-through of the input's fields.
%0 = meld.named_table ["t"] columns ["a", "b"] : !meld.relation<i32, f64>
%1 = meld.project %0 {
^bb0(%a: i32, %b: f64):
  // expected-error @+1 {{expected one value per field of the result, got 0 values for 1 field}}
  meld.yield
} : !meld.relation<i32>

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
// expected-error @+1 {{result #0 must be a relation's output fields, by position, but got 'i32'}}
%1 = meld.project %0 {
^bb0(%a: i32):
  meld.yield %a : i32
} : i32

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.project %0 {
^bb0(%a: i32):
  meld.yield %a : i32
// expected-error @+1 {{expected ':'}}
}

// -----

%0 = "meld.named_table"() <{columns = ["a", "b"], table = ["t"]}>
    : () -> !meld.relation<i32, f64>
// expected-error @+1 {{expected region argument 0 to have the type of the input's field 0, 'i32', got 'f64'}}
%1 = "meld.project"(%0) ({
^bb0(%a: f64, %b: f64):
  "meld.yield"(%a) : (f64) -> ()
}) : (!meld.relation<i32, f64>) -> !meld.relation<f64>
