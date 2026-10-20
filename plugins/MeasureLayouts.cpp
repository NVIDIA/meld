//===- MeasureLayouts.cpp - The measures asking for more than one *- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "Builtins.h"

#include "meld/Conversion/MeasureLayout.h"

#include "meld/Dialect/Meld/IR/MeldTypes.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

/// An average does not fold into itself — the average of two calls'
/// averages is not the average of their rows — so a unit is asked for
/// the sum and the count it is the quotient of instead, and the division
/// waits until both are final.
class AverageLayout : public MeasureLayout {
public:
  StringRef name() const override { return "avg"; }

  FailureOr<SmallVector<MeasureColumn>> columnsOf(MeasureOp measureOp) const override {
    Type fieldType = measureOp.getResult().getType();

    // The sum does not go in the column the average would have answered
    // from, because it does not fit there: values near the top of their
    // type add up past it long before their average leaves it.
    std::optional<Type> sumType = averageSumType(fieldType);
    if (!sumType)
      return measureOp.emitError() << "no lowering for an average of " << fieldType;

    // An average of no values is NULL and has no second answer to fall
    // back on, a quotient by a count of zero not being a number at all.
    // Substrait asks the same, declaring every average it has nullable.
    if (!isa<NullableType>(fieldType))
      return measureOp.emitError()
             << "no lowering for an average answering in a type admitting no NULL";

    // The count is of the values the sum added, which the answer divides
    // it by once every call is in.
    return SmallVector<MeasureColumn>{
        {"sum", *sumType, /*holdsAnswer=*/true},
        {"count", IntegerType::get(measureOp.getContext(), 64), /*holdsAnswer=*/false}};
  }
};

} // namespace

void mlir::meld::registerBuiltinMeasureLayouts() {
  static const AverageLayout average;
  registerMeasureLayout(&average);
}
