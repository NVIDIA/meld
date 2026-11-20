// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cudf
//
// Ordering through cuDF's own sort, over the plans the CPU runs. This is
// the one place cuDF is the better fit of the two libraries: it takes a
// null precedence per key, which is what SQL and Substrait say, where
// Arrow takes one for the whole sort and a key wanting the other end has
// to be ordered by whether it is null first.
//
// What cuDF means by that precedence is how a NULL compares with a value
// and not which end of the answer it comes out at, so a descending key is
// handed the opposite of what it reads like. Both keys below are
// descending in one plan or another, which is what makes the answers here
// worth having: they are the CPU's, column for column.
//
// RUN: meld-run %S/sort.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s

// CHECK:      discount:
// CHECK:      0.04,
// CHECK-NEXT: 0.05,
// CHECK-NEXT: 0.05,
// CHECK-NEXT: 0.06,
// CHECK-NEXT: 0.06,
// CHECK-NEXT: 0.06,
// CHECK-NEXT: 0.07,
// CHECK-NEXT: 0.07,
// CHECK-NEXT: 0.09,
// CHECK-NEXT: null

// A missing quantity is first among the rows it shares a discount with,
// and the discounts themselves put their own missing value last.
// CHECK:      quantity:
// CHECK:      13,
// CHECK-NEXT: 8,
// CHECK-NEXT: 2,
// CHECK-NEXT: null,
// CHECK-NEXT: 24,
// CHECK-NEXT: 17,
// CHECK-NEXT: 41,
// CHECK-NEXT: 28,
// CHECK-NEXT: 36,
// CHECK-NEXT: 5

// CHECK:      price:
// CHECK:      15964.03,
// CHECK-NEXT: 10210.96,
// CHECK-NEXT: 2618.42,
// CHECK-NEXT: 18967.2,
// CHECK-NEXT: 25284,
// CHECK-NEXT: 17954.55,
// CHECK-NEXT: 52481.37,
// CHECK-NEXT: 39620.34,
// CHECK-NEXT: 45983.16,
// CHECK-NEXT: 6829.05
// CHECK-NEXT: ]

// A window of an order, over rows a filter kept: cuDF slices the sorted
// table, which costs it nothing — a slice is a view of the rows and not a
// copy of them.
//
// RUN: meld-run %S/sort-fetch.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=PAGE

// PAGE:      price:
// PAGE:      39620.34,
// PAGE-NEXT: 25284,
// PAGE-NEXT: 18967.2
// PAGE-NEXT: ]

// A window with nothing ordering it is a window of the rows as they came,
// and they came the way the file has them: cuDF reads the whole column at
// once and keeps a row where it was.
//
// RUN: meld-run %S/fetch.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=ROWS

// ROWS:      quantity:
// ROWS:      41,
// ROWS-NEXT: 2
// ROWS:      price:
// ROWS:      52481.37,
// ROWS-NEXT: 2618.42

// A page past the end of the answer is empty here too.
//
// RUN: meld-run %S/fetch-no-rows.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=EMPTY

// EMPTY: quantity: double
// EMPTY-NOT: {{[0-9]}}

// A key that is not a field of the rows ordered is refused before cuDF is
// handed anything, the ordering being read off the plan the same way for
// every target.
//
// RUN: not meld-run %S/sort-invalid.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=COMPUTED

// COMPUTED: error: no ordering by a key that is not a field of the rows ordered
