// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/lineitem.csv --chunk-rows 2 --jobs 4 \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/lineitem-empty.csv | FileCheck %s

// The filter keeps nothing, so the aggregate sees no rows. SUM of no rows
// is NULL and not zero, which is what the running value carries a flag for:
// a sum of zero and a sum of nothing are not the same answer. COUNT of no
// rows is zero, and carries no flag.
//
// It holds for every call too, and for their combination: a NULL running
// total contributes nothing to the total of totals. A table with no rows at
// all leaves no running totals to combine, and still answers the same way.

// CHECK: rows:
// CHECK: 0
// CHECK: total:
// CHECK: null

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @count in @arithmetic "count:fp64"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["rows", "total"] {
    %t = meld.named_table ["t"] columns ["l_quantity"]
        : !meld.relation<!meld.nullable<f64>>

    %none = meld.filter %t {
    ^bb0(%quantity: !meld.nullable<f64>):
      %impossible = meld.literal -1.0 : f64
      %keep = meld.call @lt(%quantity, %impossible)
          : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
      meld.yield %keep : !meld.nullable<i1>
    }

    %summary = meld.aggregate %none keys {
    ^bb0(%quantity: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%quantity: !meld.nullable<f64>):
      %rows = meld.measure all @count(%quantity)
          : (!meld.nullable<f64>) -> i64
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %rows, %total : i64, !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>>

    meld.yield %summary : !meld.relation<i64, !meld.nullable<f64>>
  }
}
