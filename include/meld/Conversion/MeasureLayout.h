//===- MeasureLayout.h - The columns a measure asks for ---------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CONVERSION_MEASURELAYOUT_H
#define MELD_CONVERSION_MEASURELAYOUT_H

#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir::meld {

/// One column of running totals a measure asks a unit for.
struct MeasureColumn {
  /// The bare name of the aggregate the column folds by, which is what
  /// `aggregateFoldFor` emits and `aggregateCombineFor` folds calls with.
  StringRef fold;

  /// The type the column is held in: the measure's own, except for an
  /// average's two.
  Type fieldType;

  /// Whether the measure's answer is held in this column, as against the
  /// count an average is divided by.
  bool holdsAnswer = true;
};

/// The columns `measureOp`, resolved to the Substrait function key `key`,
/// asks a unit for, in the order it writes them.
FailureOr<SmallVector<MeasureColumn>> measureColumnsOf(MeasureOp measureOp, StringRef key);

} // namespace mlir::meld

#endif // MELD_CONVERSION_MEASURELAYOUT_H
