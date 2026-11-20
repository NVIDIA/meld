// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/group-by-pairs.csv | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/group-by-pairs.csv --chunk-rows 1 --jobs 4 \
// RUN:   | FileCheck %s
// RUN: %if cuda %{ meld-run %s --target gpu --table t=%S/Inputs/group-by-pairs.csv \
// RUN:   | FileCheck %s %}

// An aggregate of no measures answers its distinct keys, which is how
// Sirius counts a column's distinct values in each group: the pairs of a
// group's key and a value, a NULL value one of them like any other.
//
//   k  v
//   1  10 10 NULL 30 NULL
//   2  20 20

// CHECK:      k: int64 not null
// CHECK:      v: int64

// CHECK:      k:
// CHECK:      1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1,
// CHECK-NEXT: 2
// CHECK-NEXT: ]

// CHECK:      v:
// CHECK:      10,
// CHECK-NEXT: 30,
// CHECK-NEXT: null,
// CHECK-NEXT: 20
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.root names ["k", "v"] {
    %t = meld.named_table ["t"] columns ["k", "v"]
        : !meld.relation<i64, !meld.nullable<i64>>

    %pairs = meld.aggregate %t keys {
    ^bb0(%k: i64, %v: !meld.nullable<i64>):
      meld.yield %k, %v : i64, !meld.nullable<i64>
    } measures {
    ^bb0(%k: i64, %v: !meld.nullable<i64>):
      meld.yield
    } : !meld.relation<i64, !meld.nullable<i64>>

    %ordered = meld.sort %pairs {
    ^bb0(%k: i64, %v: !meld.nullable<i64>):
      meld.yield %k, %v : i64, !meld.nullable<i64>
    } directions [asc_nulls_last, asc_nulls_last]

    meld.yield %ordered : !meld.relation<i64, !meld.nullable<i64>>
  }
}
