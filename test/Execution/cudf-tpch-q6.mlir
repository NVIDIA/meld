// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cudf
//
// TPC-H Q6 through cuDF's kernels. The same plan the CPU and the GPU
// backends run, by a route that shares no code with either: the filter is
// a mask and a gather, the projection an expression cuDF evaluates, the
// sum a reduction. Agreement between three such different routes is worth
// more than any one of them being checked against a number.
//
// RUN: meld-run %S/tpch-q6.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s

// CHECK: revenue: double
// CHECK: 1718.742

// The filter and projection on their own, which is the same pipeline
// without the reduction at the end. cuDF keeps the rows in order, having
// no reason not to.
//
// RUN: meld-run %S/filter-project.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=ROWS

// ROWS: revenue: double
// ROWS: 1077.273
// ROWS: 510.548
// ROWS: 130.921
