// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// `all` is the only count that is not a number of rows, so a count written
// as the -1 it is held as is rejected rather than read as one.
%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
// expected-error @+1 {{expected a count of no rows or more, or 'all', got -1}}
%1 = meld.fetch %0 offset 0 count -1 : !meld.relation<i32>

// -----

// Rows are skipped, never un-skipped.
%0 = meld.named_table ["t"] columns ["a"] : !meld.relation<i32>
// expected-error @+1 {{attribute 'offset' failed to satisfy constraint: 64-bit signless integer attribute whose value is non-negative}}
%1 = meld.fetch %0 offset -2 count 1 : !meld.relation<i32>

// -----

// -1 is the only count below zero, and it is `all`. The custom syntax
// cannot state another, so this uses the generic form.
%0 = "meld.named_table"() <{columns = ["a"], table = ["t"]}>
    : () -> !meld.relation<i32>
// expected-error @+1 {{attribute 'count' failed to satisfy constraint: 64-bit signless integer attribute whose minimum value is -1}}
%1 = "meld.fetch"(%0) <{offset = 0 : i64, count = -2 : i64}>
    : (!meld.relation<i32>) -> !meld.relation<i32>

// -----

// A fetch takes rows away and leaves the fields alone.
%0 = "meld.named_table"() <{columns = ["a"], table = ["t"]}>
    : () -> !meld.relation<i32>
// expected-error @+1 {{requires the same type for all operands and results}}
%1 = "meld.fetch"(%0) <{offset = 0 : i64, count = 1 : i64}>
    : (!meld.relation<i32>) -> !meld.relation<f64>
