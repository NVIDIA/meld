// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// Rows of strings on the GPU, gathered on the card or brought back, and
// read through 64-bit offsets as well as 32-bit ones.
//
// RUN: meld-run %S/project-varchar.mlir --target gpu \
// RUN:   --table tpch.customer=%S/Inputs/customer-phones.csv | FileCheck %S/project-varchar.mlir
// RUN: meld-run %S/project-varchar.mlir --target gpu --chunk-rows 3 --wide-string-offsets \
// RUN:   --table tpch.customer=%S/Inputs/customer-phones.csv | FileCheck %S/project-varchar.mlir
// RUN: meld-run %S/project-varchar.mlir --target gpu --answer-on-device --device-inputs \
// RUN:   --table tpch.customer=%S/Inputs/customer-phones.csv > %t
// RUN: FileCheck %s < %t
// RUN: FileCheck %S/project-varchar.mlir < %t
// RUN: meld-run %S/project-varchar.mlir --target gpu --answer-on-device --device-inputs \
// RUN:   --wide-string-offsets --table tpch.customer=%S/Inputs/customer-phones.csv > %t.wide
// RUN: FileCheck %s < %t.wide
// RUN: FileCheck %S/project-varchar.mlir < %t.wide

// CHECK: answer: 7 rows left on the GPU
