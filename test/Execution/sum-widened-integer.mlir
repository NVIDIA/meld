// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: %python -c "print('k,v'); [print(f'{row % 3},{\"\" if row == 6 else 2000000000 - row}') for row in range(7)]" > %t.csv
// RUN: meld-run %s --table t=%t.csv | FileCheck %s
// RUN: meld-run %s --table t=%t.csv --chunk-rows 2 --jobs 3 | FileCheck %s

// Sums of i32s that leave the range of an i32, added up in an i64.
//
//   k  v
//   0  2000000000, 1999999997, NULL
//   1  1999999999, 1999999996
//   2  1999999998, 1999999995

// CHECK:      ----
// CHECK-NEXT: k:
// CHECK-NEXT: [
// CHECK-NEXT: [
// CHECK-NEXT: 0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 2
// CHECK:      total:
// CHECK-NEXT: [
// CHECK-NEXT: [
// CHECK-NEXT: 3999999997,
// CHECK-NEXT: 3999999995,
// CHECK-NEXT: 3999999993
// CHECK:      ----
// CHECK-NEXT: all:
// CHECK-NEXT: [
// CHECK-NEXT: [
// CHECK-NEXT: 11999999985

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:i32"

  meld.root names ["k", "total"] {
    %t = meld.named_table ["t"] columns ["k", "v"] : !meld.relation<i32, !meld.nullable<i32>>

    %groups = meld.aggregate %t keys {
    ^bb0(%k: i32, %v: !meld.nullable<i32>):
      meld.yield %k : i32
    } measures {
    ^bb0(%k: i32, %v: !meld.nullable<i32>):
      %total = meld.measure all @sum(%v) : (!meld.nullable<i32>) -> !meld.nullable<i64>
      meld.yield %total : !meld.nullable<i64>
    } : !meld.relation<i32, !meld.nullable<i64>>

    %ordered = meld.sort %groups {
    ^bb0(%k: i32, %total: !meld.nullable<i64>):
      meld.yield %k : i32
    } directions [asc_nulls_last]

    meld.yield %ordered : !meld.relation<i32, !meld.nullable<i64>>
  }

  meld.root names ["all"] {
    %t = meld.named_table ["t"] columns ["k", "v"] : !meld.relation<i32, !meld.nullable<i32>>

    %total = meld.aggregate %t keys {
    ^bb0(%k: i32, %v: !meld.nullable<i32>):
      meld.yield
    } measures {
    ^bb0(%k: i32, %v: !meld.nullable<i32>):
      %all = meld.measure all @sum(%v) : (!meld.nullable<i32>) -> !meld.nullable<i64>
      meld.yield %all : !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>>

    meld.yield %total : !meld.relation<!meld.nullable<i64>>
  }
}
