//===- GroupTableKind.cpp - Where a group's running totals are --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The registry alone. The kinds of table Meld can put groups in are
// registered from `plugins`.
//
//===----------------------------------------------------------------------===//

#include "meld/Conversion/GroupTableKind.h"

#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Never torn down, because what is registered may outlive a static of this
/// library.
llvm::StringMap<const GroupTableKind *> &registry() {
  static auto *kinds = new llvm::StringMap<const GroupTableKind *>;
  return *kinds;
}

} // namespace

void mlir::meld::registerGroupTableKind(const GroupTableKind *kind) {
  registry()[kind->name()] = kind;
}

const GroupTableKind *mlir::meld::groupTableKindFor(StringRef name) {
  return registry().lookup(name);
}
