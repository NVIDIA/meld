// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// A filter on the GPU produces the same rows as one on the CPU, but not in
// the same order, and not reliably in any order: lanes claim their output
// rows as they reach them, and nothing decides which lane reaches one
// first. So the rows are checked as a set, which is all a relation is.
//
// RUN: meld-run %S/filter-project.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %S/filter-project.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %S/filter-project.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 16 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s

// CHECK: revenue: double
// CHECK-DAG: 1077.273
// CHECK-DAG: 510.548
// CHECK-DAG: 130.921

// Three rows qualify and three come back, so nothing was dropped by two
// lanes claiming the same row and nothing was left over from the rows that
// did not qualify.
// RUN: meld-run %S/filter-project.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=COUNT
// COUNT: 3
