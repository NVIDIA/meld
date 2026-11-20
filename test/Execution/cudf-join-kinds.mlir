// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cudf
//
// RUN: not meld-run %S/join-kinds.mlir --target cudf \
// RUN:   --table t.l=%S/Inputs/join-left.csv --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.rn=%S/Inputs/join-right-null.csv 2>&1 | FileCheck %s

// cuDF is not asked for the joins beside the inner one.

// CHECK: error: cuDF has no operation for this relational operation
// CHECK-NEXT: meld.join left
