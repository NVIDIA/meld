// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Meld's driver registers the dialects Meld writes and the ones it lowers
// into, and nothing else, so an op from any other dialect is an error rather
// than something that silently round-trips.

// RUN: not meld-opt %s 2>&1 | FileCheck %s

// CHECK: error: Dialect `tensor' not found for custom op 'tensor.empty'
// CHECK: note: Registered dialects: arith, builtin, {{(cf, codec, )?}}func, llvm, meld, {{(nvvm, )?}}scf
%t = tensor.empty() : tensor<4xf32>
