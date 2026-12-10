// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// String keys on the GPU: thousands of groups, some NULL, gathered into a
// strings column on the card, or brought back to the host, and across a
// table that has to grow, read through 64-bit offsets as well as 32-bit
// ones.
//
// RUN: %python -c "print('l_suppkey,l_quantity'); [print(('' if row % 97 == 0 else 'supplier#' + str(row % 3000)) + ',' + str(row % 50)) for row in range(20000)]" > %t.csv
// RUN: meld-run %S/group-by-varchar.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-string-flags.csv \
// RUN:   | FileCheck %S/group-by-varchar.mlir
// RUN: meld-run %S/group-by-varchar.mlir --target gpu --chunk-rows 3 --wide-string-offsets \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-string-flags.csv \
// RUN:   | FileCheck %S/group-by-varchar.mlir
// RUN: meld-run %s --target gpu --table tpch.lineitem=%t.csv -o %t.host.arrow
// RUN: meld-run %S/Inputs/string-answer-fingerprint.mlir --table answer=%t.host.arrow \
// RUN:   | FileCheck %s --check-prefix=SUMS
// RUN: meld-run %s --target gpu --answer-on-device --table tpch.lineitem=%t.csv \
// RUN:   -o %t.device.arrow | FileCheck %s
// RUN: meld-run %S/Inputs/string-answer-fingerprint.mlir --table answer=%t.device.arrow \
// RUN:   | FileCheck %s --check-prefix=SUMS
// RUN: meld-run %s --target gpu --answer-on-device --group-table-slots 1 \
// RUN:   --table tpch.lineitem=%t.csv -o %t.grown.arrow | FileCheck %s
// RUN: meld-run %S/Inputs/string-answer-fingerprint.mlir --table answer=%t.grown.arrow \
// RUN:   | FileCheck %s --check-prefix=SUMS

// CHECK: answer: 3001 rows left on the GPU

// SUMS:      ----
// SUMS:      groups:
// SUMS-NEXT: [
// SUMS-NEXT: [
// SUMS-NEXT: 3001
// SUMS:      total:
// SUMS-NEXT: [
// SUMS-NEXT: [
// SUMS-NEXT: 490000
// SUMS:      picked:
// SUMS-NEXT: [
// SUMS-NEXT: [
// SUMS-NEXT: 238

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:i64"

  meld.root names ["supplier", "quantity"] {
    %lineitem = meld.named_table ["tpch", "lineitem"] columns ["l_suppkey", "l_quantity"]
        : !meld.relation<!meld.nullable<!meld.varchar>, i64>

    %groups = meld.aggregate %lineitem keys {
    ^bb0(%supplier: !meld.nullable<!meld.varchar>, %quantity: i64):
      meld.yield %supplier : !meld.nullable<!meld.varchar>
    } measures {
    ^bb0(%supplier: !meld.nullable<!meld.varchar>, %quantity: i64):
      %total = meld.measure all @sum(%quantity) : (i64) -> !meld.nullable<i64>
      meld.yield %total : !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<!meld.varchar>, !meld.nullable<i64>>

    meld.yield %groups : !meld.relation<!meld.nullable<!meld.varchar>, !meld.nullable<i64>>
  }
}
