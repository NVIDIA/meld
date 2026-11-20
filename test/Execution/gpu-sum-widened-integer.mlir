// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// RUN: %python -c "print('k,v'); [print(f'{row % 3},{\"\" if row == 6 else 2000000000 - row}') for row in range(7)]" > %t.csv
// RUN: meld-run %S/sum-widened-integer.mlir --target gpu --table t=%t.csv \
// RUN:   | FileCheck %S/sum-widened-integer.mlir
// RUN: meld-run %S/sum-widened-integer.mlir --target gpu --device-inputs --chunk-rows 2 \
// RUN:   --table t=%t.csv | FileCheck %S/sum-widened-integer.mlir
