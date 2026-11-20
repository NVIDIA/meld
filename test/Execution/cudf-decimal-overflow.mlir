// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cudf
//
// RUN: not meld-run %s --target cudf --table t=%S/Inputs/decimal-overflow-fits.csv 2>&1 \
// RUN:   | FileCheck %s

// cuDF wraps a sum it overflows, so one capped short of what it can come
// to is refused.

// CHECK: error: cuDF does not check 'add' to '!meld.decimal<38, 2>' for overflow

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic_decimal.yaml"
  meld.function @add in @arithmetic "add:dec_dec"

  meld.root names ["total"] {
    %t = meld.named_table ["t"] columns ["b", "c"]
        : !meld.relation<!meld.decimal<38, 2>, !meld.decimal<38, 0>>

    %projected = meld.project %t {
    ^bb0(%b: !meld.decimal<38, 2>, %c: !meld.decimal<38, 0>):
      %total = meld.call @add(%b, %c)
          : (!meld.decimal<38, 2>, !meld.decimal<38, 0>) -> !meld.decimal<38, 2>
      meld.yield %total : !meld.decimal<38, 2>
    } : !meld.relation<!meld.decimal<38, 2>>

    meld.yield %projected : !meld.relation<!meld.decimal<38, 2>>
  }
}
