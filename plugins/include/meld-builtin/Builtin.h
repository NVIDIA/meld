//===- Builtin.h - Registering the implementations Meld ships ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// One call per face, because the two link against different things: a
// program that only lowers a plan takes the first, and one that runs what
// it lowered takes both.
//
// Called before a plan is lowered, and not while one is being: the
// registries are written here and read there.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_BUILTIN_BUILTIN_H
#define MELD_BUILTIN_BUILTIN_H

namespace mlir::meld {

/// The aggregates a unit folds with, the measures laid out as more than one
/// column, and the kinds of group table a unit can find a slot in.
void registerBuiltinLowering();

/// How the running values one call left behind fold into another's.
void registerBuiltinExecution();

} // namespace mlir::meld

#endif // MELD_BUILTIN_BUILTIN_H
