// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// Ordering over the plans the CPU runs. A sort is a pipeline breaker, so
// the card never sees one: what the launch answers with is the rows, and
// putting them in order is Arrow's work on the answer once it is back.
// That is why the plans here need nothing said about the target, and why a
// grid of one lane and a grid of hundreds answer alike. Every plan run
// below asks for an order with a single answer; `fetch.mlir`, which takes a
// window of the rows in the order they happened to arrive in, asks
// something only a CPU run can answer and is not run here.
//
// RUN: meld-run %S/sort.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %S/sort.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %S/sort.mlir --target gpu --chunk-rows 1 \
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

// A window of an order, over rows a filter picked out. Which slot a lane
// claims for a row it kept is whichever slot it won, so the rows reach the
// sort in an order no run has to agree with another about — and the answer
// is still the CPU's, because the order asked for leaves no two of them
// equal. This is the one place a card and a sort meet, and all it takes is
// that the question have a single answer.
//
// RUN: meld-run %S/sort-fetch.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=PAGE
// RUN: meld-run %S/sort-fetch.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=PAGE
// RUN: meld-run %S/sort-fetch.mlir --target gpu --chunk-rows 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=PAGE

// PAGE:      price:
// PAGE:      39620.34,
// PAGE-NEXT: 25284,
// PAGE-NEXT: 18967.2
// PAGE-NEXT: ]

// Groups put in order, which the card has even less to do with: the
// grouping is a pipeline breaker of its own and the ordering runs above
// it, on what the folded table says.
//
// RUN: meld-run %S/group-by-sort.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=GROUPS
// RUN: meld-run %S/group-by-sort.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=GROUPS

// GROUPS:      flag:
// GROUPS:      1,
// GROUPS-NEXT: 1,
// GROUPS-NEXT: 0

// GROUPS:      status:
// GROUPS:      1,
// GROUPS-NEXT: 0,
// GROUPS-NEXT: 1

// GROUPS:      revenue:
// GROUPS:      70,
// GROUPS-NEXT: 100,
// GROUPS-NEXT: 110
// GROUPS-NEXT: ]

// A key stored as codes, which the card has nothing to do with either: it
// answers with the codes, the answer is decoded, and the strings are what
// Arrow puts in order. The dictionary here stored 'N' first, so the codes
// run the other way from the strings and the order is the strings'.
//
// RUN: meld-run %S/sort-dict-string.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag-unsorted.dict \
// RUN:   | FileCheck %S/sort-dict-string.mlir --check-prefix=STORED-N-FIRST

// A key that is not a field of the rows ordered is refused before anything
// is compiled, so the card is no more asked to work one out than the CPU
// is.
//
// RUN: not meld-run %S/sort-invalid.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=COMPUTED

// COMPUTED: error: no ordering by a key that is not a field of the rows ordered
