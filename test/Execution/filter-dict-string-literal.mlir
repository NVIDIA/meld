// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict | FileCheck %s

// The plan asks for a string of no stated domain; the column it is compared
// against is of one, and that is the domain it is a string of. The
// dictionary bound to that domain says which code it is: 'N' is the second
// string stored, so it is code 1, which is the flag of the five rows priced
// 50, 30, 10, 20 and 60.

// CHECK:      price:
// CHECK:      50
// CHECK-NEXT: 30
// CHECK-NEXT: 10
// CHECK-NEXT: 20
// CHECK-NEXT: 60

// A string the dictionary does not hold is no row's: it encodes to a code
// no row carries, rather than failing.

// CHECK:      ----
// CHECK-NEXT: price:
// CHECK-NEXT: [
// CHECK-NOT:  {{[0-9]}}

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @eq in @arithmetic "equal:i32_i32"

  meld.root names ["price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_extendedprice"]
        : !meld.relation<!meld.dict_string<"returnflag">, f64>

    %returned = meld.filter %lineitem {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %price: f64):
      %n = meld.literal #meld.string<"N">
      %keep = meld.call @eq(%flag, %n)
          : (!meld.dict_string<"returnflag">, !meld.string) -> i1
      meld.yield %keep : i1
    }

    %prices = meld.project %returned {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %price: f64):
      meld.yield %price : f64
    } : !meld.relation<f64>

    meld.yield %prices : !meld.relation<f64>
  }

  meld.root names ["price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_extendedprice"]
        : !meld.relation<!meld.dict_string<"returnflag">, f64>

    %returned = meld.filter %lineitem {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %price: f64):
      %absent = meld.literal #meld.string<"ATLANTIS">
      %keep = meld.call @eq(%flag, %absent)
          : (!meld.dict_string<"returnflag">, !meld.string) -> i1
      meld.yield %keep : i1
    }

    %prices = meld.project %returned {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %price: f64):
      meld.yield %price : f64
    } : !meld.relation<f64>

    meld.yield %prices : !meld.relation<f64>
  }
}
