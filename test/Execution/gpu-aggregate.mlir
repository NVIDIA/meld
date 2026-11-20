// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// The aggregates on the GPU, over the plans the CPU runs. Every lane keeps
// running totals of its own and leaves them as a row, so the runtime folds
// far more partial rows here than it does for a CPU run, which leaves one
// per call. The answers are the same either way.
//
// RUN: meld-run %S/aggregate.mlir --target gpu \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %S/aggregate.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %S/aggregate.mlir --target gpu --chunk-rows 2 \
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

// Nothing counted is still an answer: a count of nothing is zero, a sum of
// nothing is NULL. On a GPU a lane with no rows writes no partial at all,
// so this is what the runtime makes of having been given none.
//
// RUN: meld-run %S/aggregate-no-rows.mlir --target gpu \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=EMPTY
// RUN: meld-run %S/aggregate-no-rows.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 4 --table t=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=EMPTY

// EMPTY: rows:
// EMPTY: 0
// EMPTY: total:
// EMPTY: null

// An average is where a lane's keeping running totals of its own is the
// whole point. A lane cannot answer with an average — it has seen the
// rows it has seen and nothing tells it how that compares with the rest —
// so what it leaves is a sum and a count, which is also all a CPU call
// leaves, and one division answers for every lane of the launch at once.
//
// Three ways of dividing the same work, which have to agree: one lane for
// the whole table, a lane per row, and a grid reading the table in
// fragments, where a lane walks its row of every fragment in turn and adds
// into the one running total it carries through them.
//
// RUN: meld-run %S/average.mlir --target gpu \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=MEAN
// RUN: meld-run %S/average.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=MEAN
// RUN: meld-run %S/average.mlir --target gpu --chunk-rows 2 \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=MEAN

// The counts and `total` are exact whichever way it ran, because an
// integer sum does not care in what order it is taken, and neither does
// the one division that follows it.
// MEAN: rows:
// MEAN: 9
// MEAN: mean:
// MEAN: 19.333333333333332
// MEAN: total:
// MEAN: 174

// A sum of doubles does care. Which lanes add which rows is the card's to
// decide, and splitting the table into fragments is another way of
// arriving at a grouping, so the last places move between these runs —
// 23591.308 for some of them and 23591.307999999997 for others, the same
// ten values added in a different order. Checking every digit would be
// asserting one of those orders rather than the answer, so the digits that
// a reassociation can move are left unpinned.
// MEAN: mean_price:
// MEAN: 23591.30{{[0-9]*}}

// The same, over values whose sums do not fit the type the averages
// answer in. A lane folds into the wider column the sum needs, so what
// reaches the card is the widening already done and nothing it has to
// know about.
//
// RUN: meld-run %S/average-narrow.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s --check-prefix=NARROW
// RUN: meld-run %S/average-narrow.mlir --target gpu --chunk-rows 2 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s --check-prefix=NARROW

// NARROW: mean_partkey:
// NARROW: 1800000000
// NARROW: mean_discount:
// NARROW: 2.3999999e+38
