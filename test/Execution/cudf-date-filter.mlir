// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cudf
//
// A date range through cuDF's kernels, which hold a date as a timestamp at
// day resolution rather than as the count of days the dialect and the other
// two backends hold it as. The range is the same range either way, and the
// rows it keeps are the same rows.
//
// RUN: meld-run %S/date-filter.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s

// CHECK: shipped: double
// CHECK: 180328.71
