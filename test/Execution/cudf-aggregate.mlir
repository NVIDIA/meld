// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cudf
//
// The aggregates through cuDF's reductions. A count is not one of them:
// cuDF already knows how many rows a column has and how many are null, so
// counting is subtraction rather than a pass over the data.
//
// RUN: meld-run %S/aggregate.mlir --target cudf \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s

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

// A root asking for the measures in an order of its own costs cuDF
// nothing either: the reductions answer in the order they are written in
// and the answer is read off those columns, so the choice is which
// column view goes where.
//
// RUN: meld-run %S/aggregate-chosen.mlir --target cudf \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=CHOSEN

// CHOSEN: total:
// CHOSEN: 174
// CHOSEN: rows:
// CHOSEN: 9
// CHOSEN: total_again:
// CHOSEN: 174

// An average costs cuDF nothing extra either, and for the opposite reason
// to everything else here: cuDF is handed the whole column at once, so
// there are no partials to fold and nothing an average has to be taken
// apart into. It reduces to a mean directly, where Meld's own units are
// asked for the sum and the count. Both arrive at the same quotient.
//
// RUN: meld-run %S/average.mlir --target cudf \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=MEAN

// MEAN: rows:
// MEAN: 9
// MEAN: mean:
// MEAN: 19.333333333333332
// MEAN: total:
// MEAN: 174
// MEAN: mean_price:
// MEAN: 23591.308

// An average into a narrower type than its values add up in. cuDF's mean
// answers in a floating-point type whatever it averaged, so this is the
// one reduction the runner narrows after the fact — arriving at the same
// answer as a unit does by the same two steps, a quotient taken wide and
// then put in the type the plan asked for.
//
// RUN: meld-run %S/average-narrow.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s --check-prefix=NARROW

// NARROW: mean_partkey:
// NARROW: 1800000000
// NARROW: mean_discount:
// NARROW: 2.3999999e+38

// A reduction over nothing answers with a scalar that is not valid, which
// is the NULL a sum of no rows should be; a count of no rows is still a
// number, and it is zero.
//
// RUN: meld-run %S/aggregate-no-rows.mlir --target cudf \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=EMPTY

// EMPTY: rows:
// EMPTY: 0
// EMPTY: total:
// EMPTY: null
