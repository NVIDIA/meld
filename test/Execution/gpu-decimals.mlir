// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// Decimals on the GPU: read and written, the 128-bit literal among them,
// and compared and multiplied across scales. Lanes write their rows in no
// set order, so the rows are checked as a set.
//
// RUN: meld-run %S/decimal-columns.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=COLUMNS
// RUN: meld-run %S/decimal-arithmetic.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=ARITHMETIC

// COLUMNS: price: decimal64(15, 2)
// COLUMNS: discount: decimal64(15, 2)
// COLUMNS: wide: decimal128(38, 2)
// COLUMNS: quantity: decimal32(9, 1)
// COLUMNS-DAG: 17954.55
// COLUMNS-DAG: 45983.16
// COLUMNS-DAG: 6829.05
// COLUMNS-DAG: 2618.42
// COLUMNS-DAG: null
// COLUMNS-DAG: -123456789012345678901234567890.12
// COLUMNS-DAG: 36.0

// ARITHMETIC: revenue: decimal128(30, 4)
// ARITHMETIC: charge: decimal128(31, 4)
// ARITHMETIC-DAG: 1077.2730
// ARITHMETIC-DAG: 510.5480
// ARITHMETIC-DAG: 130.9210
// ARITHMETIC-DAG: 16877.2770
// ARITHMETIC-DAG: 9700.4120
// ARITHMETIC-DAG: 2487.4990
