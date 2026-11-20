// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// --device names the GPU a run is made on. The first is there on any
// machine that runs these tests, and no machine has a millionth.
//
// RUN: meld-run %S/aggregate.mlir --target gpu --device 0 \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: not meld-run %S/aggregate.mlir --target gpu --device 1000000 \
// RUN:   --table t=%S/Inputs/lineitem.csv 2>&1 | FileCheck %s --check-prefix=MISSING

// CHECK: rows: int64 not null

// MISSING: there is no GPU 1000000; this machine has
