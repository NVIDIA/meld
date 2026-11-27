// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/lineitem.csv --chunk-rows 2 --jobs 4 \
// RUN:   | FileCheck %s

// Four measures over l_quantity, whose ten rows are
// 17, 36, 8, 28, 24, NULL, 5, 13, 41, 2.
//
// COUNT sees nine values, not ten: a NULL is not a value. The other three
// skip it as well, so MIN is 2 and MAX is 41 rather than anything derived
// from the NULL's zeroed payload.

// CHECK-DAG: rows: int64 not null
// CHECK-DAG: total: double
// CHECK-DAG: smallest: double
// CHECK-DAG: largest: double

// CHECK: rows:
// CHECK: 9
// CHECK: total:
// CHECK: 174
// CHECK: smallest:
// CHECK: 2
// CHECK: largest:
// CHECK: 41

// A NaN orders above every number: it is the greatest wherever it is, and
// the least passes over it. The quantities of lineitem-nan.csv are
// 10, NaN, -4, 7, 7, NULL, NULL, -9, -3, NaN.
//
// RUN: meld-run %s --table t=%S/Inputs/lineitem-nan.csv | FileCheck %s --check-prefix=NAN
// RUN: meld-run %s --table t=%S/Inputs/lineitem-nan.csv --chunk-rows 1 --jobs 4 \
// RUN:   | FileCheck %s --check-prefix=NAN

// NAN: rows:
// NAN: 8
// NAN: total:
// NAN: nan
// NAN: smallest:
// NAN: -9
// NAN: largest:
// NAN: nan

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @min in @arithmetic "min:fp64"
  meld.function @max in @arithmetic "max:fp64"

  meld.root names ["rows", "total", "smallest", "largest"] {
    %t = meld.named_table ["t"] columns ["l_quantity"]
        : !meld.relation<!meld.nullable<f64>>

    %summary = meld.aggregate %t keys {
    ^bb0(%quantity: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%quantity: !meld.nullable<f64>):
      %rows = meld.measure all @count(%quantity)
          : (!meld.nullable<f64>) -> i64
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %smallest = meld.measure all @min(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %largest = meld.measure all @max(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %rows, %total, %smallest, %largest
          : i64, !meld.nullable<f64>, !meld.nullable<f64>,
            !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>, !meld.nullable<f64>,
                       !meld.nullable<f64>>

    meld.yield %summary
        : !meld.relation<i64, !meld.nullable<f64>, !meld.nullable<f64>,
                         !meld.nullable<f64>>
  }
}
