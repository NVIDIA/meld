// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cudf
//
// RUN: not meld-run %s --target cudf --table t=%S/Inputs/integer-overflow-fits.csv 2>&1 \
// RUN:   | FileCheck %s

// cuDF wraps an integer sum it overflows, so one is refused.

// CHECK: error: cuDF does not check 'add' to 'i32' for overflow

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.function @add in @arithmetic "add:i32_i32"

  meld.root names ["total"] {
    %t = meld.named_table ["t"] columns ["b", "c"] : !meld.relation<i32, i64>

    %projected = meld.project %t {
    ^bb0(%b: i32, %c: i64):
      %total = meld.call @add(%b, %b) : (i32, i32) -> i32
      meld.yield %total : i32
    } : !meld.relation<i32>

    meld.yield %projected : !meld.relation<i32>
  }
}
