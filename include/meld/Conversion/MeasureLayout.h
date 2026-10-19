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

/// How a measure is laid out in a unit's columns, for the measures whose
/// layout is not the one column they answer from.
class MeasureLayout {
public:
  virtual ~MeasureLayout() = default;

  /// The bare Substrait name it answers to.
  virtual StringRef name() const = 0;

  /// The columns `measureOp` asks a unit for, in the order it writes
  /// them. Exactly one of them holds the answer.
  virtual FailureOr<SmallVector<MeasureColumn>> columnsOf(MeasureOp measureOp) const = 0;
};

/// Makes `layout` how the measure its name names is laid out, in place of
/// any registered under that name, and for as long as the process runs.
///
/// For startup: nothing holds this against a plan being lowered at the
/// same time.
void registerMeasureLayout(const MeasureLayout *layout);

/// The columns `measureOp`, resolved to the Substrait function key `key`,
/// asks a unit for. A measure with no layout registered for it is the one
/// column it answers from, folding by its own name.
FailureOr<SmallVector<MeasureColumn>> measureColumnsOf(MeasureOp measureOp, StringRef key);

} // namespace mlir::meld

#endif // MELD_CONVERSION_MEASURELAYOUT_H
