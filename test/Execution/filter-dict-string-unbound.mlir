// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: not meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv 2>&1 \
// RUN:   | FileCheck %s

// Reading the column needs no dictionary, since the codes are in the file.
// Comparing it against a string does, and nothing is bound here.
//
// The answer is the quantity, so nothing in it has to be decoded: what
// wants the dictionary is the string the plan compares against, and the
// want is reported where the comparison is compiled.

// CHECK: error: no dictionary bound to domain 'returnflag'

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @eq in @arithmetic "equal:i32_i32"

  meld.root names ["quantity"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_quantity"]
        : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>>

    %returned = meld.filter %lineitem {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %quantity: !meld.nullable<f64>):
      %n = meld.literal #meld.string<"N">
      %keep = meld.call @eq(%flag, %n)
          : (!meld.dict_string<"returnflag">, !meld.string) -> i1
      meld.yield %keep : i1
    }

    %quantities = meld.project %returned {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %quantity: !meld.nullable<f64>):
      meld.yield %quantity : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>

    meld.yield %quantities : !meld.relation<!meld.nullable<f64>>
  }
}
