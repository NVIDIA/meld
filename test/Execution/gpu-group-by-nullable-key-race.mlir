// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// A key that may be NULL says which it is with a bit of the key column's
// validity bitmap, written by the lane that claims the slot. Eight slots
// share a byte of it, and the lanes of a launch claim slots side by side
// at once, so a bit written by reading the byte, changing it and writing
// it back could undo a neighbour's: that group's key would read as NULL,
// and the next row of the group would claim a slot of its own.
//
// Sixteen keys, none of them NULL, in a table that starts at sixteen slots,
// so that every group is a neighbour of every other: each answers with
// the 4096 rows it has, and none answers NULL.
//
// RUN: %python -c "print('l_suppkey,l_quantity'); [print(f'{1 + row % 16},1.0') for row in range(65536)]" > %t.csv
// RUN: meld-run %s --target gpu --group-table-slots 16 \
// RUN:   --table tpch.lineitem=%t.csv | FileCheck %s
// RUN: meld-run %s --target gpu --group-table-slots 16 --gpu-block-size 32 \
// RUN:   --table tpch.lineitem=%t.csv | FileCheck %s

// CHECK:      ----
// CHECK-NEXT: supplier:
// CHECK-NOT:  null
// CHECK:      lines:
// CHECK-NEXT: [
// CHECK-NEXT: [
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096,
// CHECK-NEXT: 4096
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["supplier", "lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_suppkey", "l_quantity"]
        : !meld.relation<!meld.nullable<i64>, f64>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%supplier: !meld.nullable<i64>, %quantity: f64):
      meld.yield %supplier : !meld.nullable<i64>
    } measures {
    ^bb0(%supplier: !meld.nullable<i64>, %quantity: f64):
      %lines = meld.measure all @count(%quantity) : (f64) -> i64
      meld.yield %lines : i64
    } : !meld.relation<!meld.nullable<i64>, i64>

    meld.yield %grouped : !meld.relation<!meld.nullable<i64>, i64>
  }
}
