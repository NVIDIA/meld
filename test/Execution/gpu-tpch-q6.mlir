// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// TPC-H Q6 on the GPU. The plan is the one tpch-q6.mlir runs on the CPU,
// unchanged and not copied, because the point is that it is the same plan:
// only where it runs differs, and not what it answers.
//
// RUN: meld-run %S/tpch-q6.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s
//
// Nor does the launch shape change the answer. One lane, a grid that does
// not divide the rows, and more lanes than there are rows all agree.
// RUN: meld-run %S/tpch-q6.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %S/tpch-q6.mlir --target gpu --gpu-block-size 32 \
// RUN:   --gpu-grid-size 7 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %S/tpch-q6.mlir --target gpu --gpu-block-size 1024 \
// RUN:   --gpu-grid-size 64 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s
//
// And neither does splitting the input, which on a GPU is a launch each.
// RUN: meld-run %S/tpch-q6.mlir --target gpu --chunk-rows 2 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s

// CHECK: revenue: double
// CHECK: 1718.742
