//===- RuntimeSymbols.h - What generated code may call ----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_RUNTIMESYMBOLS_H
#define MELD_RUNTIME_RUNTIMESYMBOLS_H

#include <span>

namespace mlir::meld {

/// One function the runtime offers the generated code, and where it is.
struct RuntimeSymbol {
  const char *name;
  void *address;
};

void registerRuntimeSymbol(RuntimeSymbol symbol);

/// Every function a compiled unit may call.
///
/// The JIT is told these outright rather than left to look them up in this
/// process, which would only work if the executable exported its own
/// symbols. That is a link option away, but it would make whether a plan
/// runs depend on how the program calling Meld was built.
std::span<const RuntimeSymbol> runtimeSymbols();

} // namespace mlir::meld

#endif // MELD_RUNTIME_RUNTIMESYMBOLS_H
