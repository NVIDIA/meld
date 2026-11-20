// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.named_table ["u"] columns ["b"] : !meld.relation<i64>
// expected-error @+1 {{expected 'left', 'left_semi', 'left_anti' or 'left_mark', got 'inner'}}
%2 = meld.join inner %0, %1 {
^bb0(%a: i32, %b: i64):
  %c = meld.literal true
  meld.yield %c : i1
} : !meld.relation<i32>, !meld.relation<i64>

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.named_table ["u"] columns ["b"] : !meld.relation<i64>
// expected-error @+1 {{expected the region to take one argument per field of the input, got 1 argument for 2 fields}}
%2 = meld.join left_semi %0, %1 {
^bb0(%a: i32):
  %c = meld.literal true
  meld.yield %c : i1
} : !meld.relation<i32>, !meld.relation<i64>

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.named_table ["u"] columns ["b"] : !meld.relation<i64>
// expected-error @+1 {{expected region argument 1 to have the type of the input's field 1, 'i64', got 'i32'}}
%2 = meld.join left_anti %0, %1 {
^bb0(%a: i32, %b: i32):
  %c = meld.literal true
  meld.yield %c : i1
} : !meld.relation<i32>, !meld.relation<i64>

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.named_table ["u"] columns ["b"] : !meld.relation<i64>
%2 = meld.join left %0, %1 {
^bb0(%a: i32, %b: i64):
  // expected-error @+1 {{expected a condition of type i1 or !meld.nullable<i1>, got 'i64'}}
  meld.yield %b : i64
} : !meld.relation<i32>, !meld.relation<i64>

// -----

%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
%1 = meld.named_table ["u"] columns ["b"] : !meld.relation<i64>
%2 = meld.join left_mark %0, %1 {
^bb0(%a: i32, %b: i64):
  %c = meld.literal true
  // expected-error @+1 {{expected a join to yield exactly one condition, got 2 values}}
  meld.yield %c, %c : i1, i1
} : !meld.relation<i32>, !meld.relation<i64>
