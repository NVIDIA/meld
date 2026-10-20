//===- AggregateFold.cpp - What an aggregate does to a value ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The registry alone. The aggregates Meld answers to are registered from
// `plugins`, like any other program's would be.
//
//===----------------------------------------------------------------------===//

#include "meld/Conversion/AggregateFold.h"

#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Never torn down, because what is registered may outlive a static of this
/// library.
llvm::StringMap<const AggregateFold *> &registry() {
  static auto *folds = new llvm::StringMap<const AggregateFold *>;
  return *folds;
}

} // namespace

void mlir::meld::registerAggregateFold(const AggregateFold *fold) {
  registry()[fold->name()] = fold;
}

const AggregateFold *mlir::meld::aggregateFoldFor(StringRef name) {
  return registry().lookup(name);
}
