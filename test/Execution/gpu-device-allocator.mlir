// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// A run handed an allocator takes all of its device memory from it, and
// gives all of it back by the time the run is done: the copies of the
// columns it reads, the room for its answer, its group table and the
// arrays a launch is handed. None of it is left on the card for a later
// query, since the allocator need not outlast the run.
//
// RUN: %python -c "print('l_suppkey,l_quantity'); [print(f'{1 + row % 4},{row % 3}.5') for row in range(4096)]" > %t.csv
// RUN: meld-run %s --target gpu --print-device-memory --print-fragment-cache \
// RUN:   --table tpch.lineitem=%t.csv | FileCheck %s
// RUN: meld-run %s --target gpu --print-device-memory --device-inputs \
// RUN:   --table tpch.lineitem=%t.csv | FileCheck %s
// In fragments too, sliced from the columns on the card, a quantity with
// no NULLs having no bitmap to slice.
// RUN: meld-run %s --target gpu --print-device-memory --device-inputs \
// RUN:   --chunk-rows 1000 --table tpch.lineitem=%t.csv | FileCheck %s

// CHECK:      ----
// CHECK:      lines:
// CHECK-NEXT: [
// CHECK-NEXT: [
// CHECK-NEXT: 1024,
// CHECK-NEXT: 1024,
// CHECK-NEXT: 1024,
// CHECK-NEXT: 1024
// CHECK-NEXT: ]
// CHECK-NOT:  on the GPU
// CHECK:      device memory: {{[1-9][0-9]*}} allocations, 0 still held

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
