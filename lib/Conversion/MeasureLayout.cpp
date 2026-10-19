//===- MeasureLayout.cpp - The columns a measure asks for -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Conversion/MeasureLayout.h"

#include "meld/Dialect/Meld/IR/MeldTypes.h"
#include "meld/Execution/ExecutionUnitABI.h"

using namespace mlir;
using namespace mlir::meld;

FailureOr<SmallVector<MeasureColumn>> mlir::meld::measureColumnsOf(MeasureOp measureOp,
                                                                   StringRef key) {
  Type fieldType = measureOp.getResult().getType();
  if (!measureNeedsCount(key))
    return SmallVector<MeasureColumn>{{bareFunctionName(key), fieldType, /*holdsAnswer=*/true}};

  // An average adds its values up in a wider type than it answers in, so
  // the column it folds into is not the column it answers from.
  std::optional<Type> sumType = averageSumType(fieldType);
  if (!sumType)
    return measureOp.emitError() << "no lowering for an average of " << fieldType;

  // The count is of the values the sum added, which the answer divides
  // it by once every call is in.
  return SmallVector<MeasureColumn>{
      {"sum", *sumType, /*holdsAnswer=*/true},
      {"count", IntegerType::get(measureOp.getContext(), 64), /*holdsAnswer=*/false}};
}
