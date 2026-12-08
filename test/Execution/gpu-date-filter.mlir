// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// A date range on the GPU. The plan is the one date-filter.mlir runs on the
// CPU, unchanged and not copied: a date is held as the count of days it is
// on both, so the comparison against a constant is the same integer one.
//
// RUN: meld-run %S/date-filter.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s
//
// Nor does the launch shape change which rows are in the range.
// RUN: meld-run %S/date-filter.mlir --target gpu --gpu-block-size 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s

// And the year a date falls in, which the runtime's device half finds.
// RUN: meld-run %S/extract-year.mlir --target gpu --chunk-rows 2 \
// RUN:   --table tpch.orders=%S/Inputs/order-dates.csv | FileCheck %S/extract-year.mlir
// RUN: meld-run %S/extract-year-infinite.mlir --target gpu --chunk-rows 2 \
// RUN:   --table tpch.orders=%S/Inputs/order-dates.csv | FileCheck %S/extract-year-infinite.mlir

// The order of the GPU's additions decides the sum's last bits.
// CHECK: shipped: double
// CHECK: {{^ *180328\.(71|709)[0-9]*$}}
