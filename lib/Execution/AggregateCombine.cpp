//===- AggregateCombine.cpp - Folding what the calls left behind -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The registry alone. What the aggregates Meld answers to combine with is
// registered from `plugins`.
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/AggregateCombine.h"

#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Never torn down, because what is registered may outlive a static of this
/// library.
llvm::StringMap<const AggregateCombine *> &registry() {
  static auto *combines = new llvm::StringMap<const AggregateCombine *>;
  return *combines;
}

} // namespace

void mlir::meld::registerAggregateCombine(const AggregateCombine *combining) {
  registry()[combining->name()] = combining;
}

const AggregateCombine *mlir::meld::aggregateCombineFor(StringRef name) {
  return registry().lookup(name);
}
