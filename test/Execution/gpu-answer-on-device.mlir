// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// A run can leave its answer on the GPU for a caller whose next step is
// there too. A unit that groups leaves its groups scattered over the
// table's slots, and they are packed on the card, in the slots' order
// rather than the keys' order the host folds them into. There are far more
// groups here than a table starts with slots, so the table grows before
// they fit and is packed over many tiles of slots; some keys and some sums
// are NULL. The answers are compared by sums any order of the same rows
// comes to, with the host's answer and what Python makes of the table.
//
// RUN: %python -c "print('l_suppkey,l_quantity,l_extendedprice'); [print(('' if row % 97 == 0 else str(row % 6000)) + ',' + ('' if row % 13 == 0 else str(row % 50)) + ',' + str(row / 4)) for row in range(20000)]" > %t.csv
// RUN: meld-run %s --target gpu --table tpch.lineitem=%t.csv -o %t.host.arrow
// RUN: meld-run %S/Inputs/answer-fingerprint.mlir --table answer=%t.host.arrow \
// RUN:   | FileCheck %s --check-prefix=SUMS
// RUN: meld-run %s --target gpu --answer-on-device --print-device-memory \
// RUN:   --table tpch.lineitem=%t.csv -o %t.device.arrow | FileCheck %s
// RUN: meld-run %S/Inputs/answer-fingerprint.mlir --table answer=%t.device.arrow \
// RUN:   | FileCheck %s --check-prefix=SUMS
// RUN: meld-run %s --target gpu --answer-on-device --group-table-slots 1 \
// RUN:   --table tpch.lineitem=%t.csv -o %t.grown.arrow | FileCheck %s --check-prefix=GROWN
// RUN: meld-run %S/Inputs/answer-fingerprint.mlir --table answer=%t.grown.arrow \
// RUN:   | FileCheck %s --check-prefix=SUMS

// CHECK:      answer: 6001 rows left on the GPU
// CHECK-NOT:  answer:
// CHECK:      device memory: {{[1-9][0-9]*}} allocations, 0 still held

// GROWN: answer: 6001 rows left on the GPU

// SUMS:      ----
// SUMS:      groups:
// SUMS-NEXT: [
// SUMS-NEXT: [
// SUMS-NEXT: 6001
// SUMS:      suppliers:
// SUMS-NEXT: [
// SUMS-NEXT: [
// SUMS-NEXT: 17997000
// SUMS:      lines:
// SUMS-NEXT: [
// SUMS-NEXT: [
// SUMS-NEXT: 18461
// SUMS:      weighted:
// SUMS-NEXT: [
// SUMS-NEXT: [
// SUMS-NEXT: 1944263488.5
// SUMS:      ----
// SUMS:      few_lines:
// SUMS-NEXT: [
// SUMS-NEXT: [
// SUMS-NEXT: 365
// SUMS:      few_dearest:
// SUMS-NEXT: [
// SUMS-NEXT: [
// SUMS-NEXT: 449737.5

// A unit that does not aggregate leaves the rows it wrote where it wrote
// them. An ungrouped aggregate is folded on the host from a row of running
// totals a lane, and the one row it comes to is copied over.
//
// RUN: meld-run %S/filter-project.mlir --target gpu --answer-on-device \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=FILTER
// RUN: meld-run %S/aggregate.mlir --target gpu --answer-on-device \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=FOLDED

// FILTER:     answer: 3 rows left on the GPU
// FILTER:     revenue: double
// FILTER-DAG: 1077.273
// FILTER-DAG: 510.548
// FILTER-DAG: 130.921

// FOLDED:     answer: 1 rows copied to the GPU
// FOLDED:     rows:
// FOLDED:     9
// FOLDED:     total:
// FOLDED:     174

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"
  meld.function @min in @arithmetic "min:fp64"
  meld.function @max in @arithmetic "max:fp64"

  meld.root names ["supplier", "quantity", "lines", "cheapest", "dearest"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_suppkey", "l_quantity", "l_extendedprice"]
        : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>, f64>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%supplier: !meld.nullable<i64>, %quantity: !meld.nullable<f64>, %price: f64):
      meld.yield %supplier : !meld.nullable<i64>
    } measures {
    ^bb0(%supplier: !meld.nullable<i64>, %quantity: !meld.nullable<f64>, %price: f64):
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %lines = meld.measure all @count(%quantity) : (!meld.nullable<f64>) -> i64
      %cheapest = meld.measure all @min(%price) : (f64) -> !meld.nullable<f64>
      %dearest = meld.measure all @max(%price) : (f64) -> !meld.nullable<f64>
      meld.yield %total, %lines, %cheapest, %dearest
          : !meld.nullable<f64>, i64, !meld.nullable<f64>, !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>, i64, !meld.nullable<f64>,
                       !meld.nullable<f64>>

    meld.yield %grouped
        : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>, i64, !meld.nullable<f64>,
                         !meld.nullable<f64>>
  }
}
