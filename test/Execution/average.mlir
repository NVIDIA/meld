// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/lineitem.csv --chunk-rows 2 --jobs 4 \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table t=%S/Inputs/lineitem.csv --chunk-rows 1 --jobs 4 \
// RUN:   | FileCheck %s

// Averages among other measures, which is where a unit's columns stop
// being the plan's one for one.
//
// An average is the one measure no call of a unit can answer for. It does
// not fold into itself: were each call to answer with its own average,
// folding those would need to know how many rows each stood for, and the
// answer would come out differently for a different number of calls. So a
// unit is asked for the sum and the count instead, which do fold, and the
// division happens once, after the last call is in.
//
// That makes four measures into six columns, and not in four of the six
// places either:
//
//   column  what the unit writes      what the plan called it
//        0  count of l_quantity       rows
//        1  sum of l_quantity         mean, with column 2
//        2  count of l_quantity       -
//        3  sum of l_quantity         total
//        4  sum of l_extendedprice    mean_price, with column 5
//        5  count of l_extendedprice  -
//
// Column 3 is worth the stare: `total` is the plan's third measure and the
// unit's fourth column, because the average in front of it took two. Every
// measure after an average sits one place further along than the plan
// would put it, and two of the plan's four columns are not a column of the
// unit at all.
//
// Columns 1 and 3 hold the same sum, and 0 and 2 the same count. Nothing
// goes looking for that: a measure is given its own column whether another
// measure would have done, and the average keeps its own pair because it
// is not entitled to the one the plan happened to ask for beside it.
//
// The same ten rows of l_quantity as `aggregate.mlir`: 17, 36, 8, 28, 24,
// NULL, 5, 13, 41, 2. Nine of them are values, and they add to 174, so the
// average is 174/9. All ten l_extendedprice are values.

// CHECK: rows: int64 not null
// CHECK: mean: double
// CHECK: total: double
// CHECK: mean_price: double

// CHECK: rows:
// CHECK: 9
// CHECK: mean:
// CHECK: 19.333333333333332
// CHECK: total:
// CHECK: 174
// CHECK: mean_price:
// CHECK: 23591.308

// A NULL is not a value, and an average is over the values: the one NULL
// quantity is in neither the sum nor the count, so it moves neither half
// of the quotient. Averaging over ten rows rather than nine values would
// answer 17.4, which is what a count of rows would have given.
// CHECK-NOT: 17.4

// An average of no rows is NULL, and the division is what would have made
// it anything else: a sum of nothing over a count of nothing is no
// average at all, so nothing is divided and the answer says so the way a
// sum of nothing does.
//
// RUN: meld-run %s --table t=%S/Inputs/lineitem-empty.csv \
// RUN:   | FileCheck %s --check-prefix=EMPTY

// EMPTY: rows:
// EMPTY: 0
// EMPTY: mean:
// EMPTY: null
// EMPTY: total:
// EMPTY: null
// EMPTY: mean_price:
// EMPTY: null

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @avg in @arithmetic "avg:fp64"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["rows", "mean", "total", "mean_price"] {
    %t = meld.named_table ["t"] columns ["l_quantity", "l_extendedprice"]
        : !meld.relation<!meld.nullable<f64>, !meld.nullable<f64>>

    %summary = meld.aggregate %t keys {
    ^bb0(%quantity: !meld.nullable<f64>, %price: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%quantity: !meld.nullable<f64>, %price: !meld.nullable<f64>):
      %rows = meld.measure all @count(%quantity)
          : (!meld.nullable<f64>) -> i64
      %mean = meld.measure all @avg(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %mean_price = meld.measure all @avg(%price)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %rows, %mean, %total, %mean_price
          : i64, !meld.nullable<f64>, !meld.nullable<f64>,
            !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>, !meld.nullable<f64>,
                       !meld.nullable<f64>>

    meld.yield %summary
        : !meld.relation<i64, !meld.nullable<f64>, !meld.nullable<f64>,
                         !meld.nullable<f64>>
  }
}
