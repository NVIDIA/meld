//===- Builtins.h - What each file of built-ins registers -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Private to this directory, and only the lowering face: `Lowering.cpp` is
// what calls these. The execution face has one file, which registers what
// is in it itself.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_BUILTIN_BUILTINS_H
#define MELD_BUILTIN_BUILTINS_H

namespace mlir::meld {

void registerBuiltinAggregateFolds();
void registerBuiltinMeasureLayouts();
void registerBuiltinGroupTableKinds();

} // namespace mlir::meld

#endif // MELD_BUILTIN_BUILTINS_H
