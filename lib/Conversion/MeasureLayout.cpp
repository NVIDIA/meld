//===- MeasureLayout.cpp - The columns a measure asks for -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The registry, and the layout every measure has until something says
// otherwise: one column, which it answers from. The measures that ask for
// more are registered from `plugins`.
//
//===----------------------------------------------------------------------===//

#include "meld/Conversion/MeasureLayout.h"

#include "meld/Execution/ExecutionUnitABI.h"

#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Never torn down, because what is registered may outlive a static of this
/// library.
llvm::StringMap<const MeasureLayout *> &registry() {
  static auto *layouts = new llvm::StringMap<const MeasureLayout *>;
  return *layouts;
}

} // namespace

void mlir::meld::registerMeasureLayout(const MeasureLayout *layout) {
  registry()[layout->name()] = layout;
}

FailureOr<SmallVector<MeasureColumn>> mlir::meld::measureColumnsOf(MeasureOp measureOp,
                                                                   StringRef key) {
  StringRef name = bareFunctionName(key);
  if (const MeasureLayout *layout = registry().lookup(name))
    return layout->columnsOf(measureOp);

  return SmallVector<MeasureColumn>{{name, measureOp.getResult().getType(), /*holdsAnswer=*/true}};
}
