// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// Two string columns compared row by row. Strings order by their bytes, as
// unsigned ones, and then by length, so a string sorts before any it is a
// prefix of: "TRUCK" before "TRUCKS", "SHIP" before "SHIP ". The é of row
// 8 is the byte 0xC3 first, which sorts after the 0x65 of an e.

// CHECK:      ----
// CHECK:      same:
// CHECK:      true
// CHECK:      false
// CHECK:      false
// CHECK:      true
// CHECK:      null
// CHECK:      false
// CHECK:      true
// CHECK:      false
// CHECK:      false
// CHECK:      before:
// CHECK:      false
// CHECK:      false
// CHECK:      true
// CHECK:      false
// CHECK:      null
// CHECK:      true
// CHECK:      false
// CHECK:      false
// CHECK:      true

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @equal in @comparison "equal:any_any"
  meld.function @lt in @comparison "lt:any_any"

  meld.root names ["key", "same", "before"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_orderkey", "l_shipmode", "l_receiptmode"]
        : !meld.relation<i64, !meld.nullable<!meld.varchar>, !meld.varchar>

    %compared = meld.project %lineitem {
    ^bb0(%key: i64, %ship: !meld.nullable<!meld.varchar>, %receipt: !meld.varchar):
      %same = meld.call @equal(%ship, %receipt)
          : (!meld.nullable<!meld.varchar>, !meld.varchar) -> !meld.nullable<i1>
      %before = meld.call @lt(%ship, %receipt)
          : (!meld.nullable<!meld.varchar>, !meld.varchar) -> !meld.nullable<i1>
      meld.yield %key, %same, %before : i64, !meld.nullable<i1>, !meld.nullable<i1>
    } : !meld.relation<i64, !meld.nullable<i1>, !meld.nullable<i1>>

    meld.yield %compared : !meld.relation<i64, !meld.nullable<i1>, !meld.nullable<i1>>
  }
}
