//===- MeldTypes.cpp - Types in the meld dialect ----------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Meld/IR/MeldTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::meld;

#include "meld/Dialect/Meld/IR/MeldEnums.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "meld/Dialect/Meld/IR/MeldTypes.cpp.inc"

//===----------------------------------------------------------------------===//
// Type predicates
//===----------------------------------------------------------------------===//

bool mlir::meld::isScalarType(Type type) {
  if (auto intType = dyn_cast<IntegerType>(type)) {
    if (!intType.isSignless())
      return false;
    // Substrait's `boolean`, `i8`, `i16`, `i32` and `i64`. Widths in between
    // have no Substrait spelling and so no meaning to a backend.
    switch (intType.getWidth()) {
    case 1:
    case 8:
    case 16:
    case 32:
    case 64:
      return true;
    default:
      return false;
    }
  }
  if (isa<Float32Type, Float64Type>(type))
    return true;
  return isa<DateType, TimestampType, DecimalType, VarcharType, DictStringType>(type);
}

bool mlir::meld::isFieldType(Type type) {
  if (auto nullableType = dyn_cast<NullableType>(type))
    return isScalarType(nullableType.getValueType());
  return isScalarType(type);
}

Type mlir::meld::valueTypeOf(Type type) {
  if (auto nullableType = dyn_cast<NullableType>(type))
    return nullableType.getValueType();
  return type;
}

std::optional<Type> mlir::meld::averageSumType(Type fieldType) {
  auto nullableType = dyn_cast<NullableType>(fieldType);
  Type valueType = nullableType ? nullableType.getValueType() : fieldType;

  Type sumType;
  if (auto intType = dyn_cast<IntegerType>(valueType)) {
    // A boolean is the one integer that is not a number, so it is the one
    // there is nothing to add up.
    if (intType.getWidth() == 1)
      return std::nullopt;
    sumType = IntegerType::get(fieldType.getContext(), 64);
  } else if (isa<Float32Type, Float64Type>(valueType)) {
    sumType = Float64Type::get(fieldType.getContext());
  } else {
    return std::nullopt;
  }

  if (!nullableType)
    return sumType;
  return NullableType::get(fieldType.getContext(), sumType);
}

//===----------------------------------------------------------------------===//
// DecimalType
//===----------------------------------------------------------------------===//

LogicalResult DecimalType::verify(function_ref<InFlightDiagnostic()> emitError, unsigned precision,
                                  unsigned scale) {
  if (precision < 1 || precision > maxPrecision)
    return emitError() << "expected a precision from 1 to " << maxPrecision << ", got "
                       << precision;
  // The digits after the point are among the digits, and cannot outnumber them.
  if (scale > precision)
    return emitError() << "expected a scale of at most the precision " << precision << ", got "
                       << scale;
  return success();
}

std::optional<unsigned> DecimalType::exactPrecisionOf(StringRef name,
                                                      ArrayRef<DecimalType> operands) {
  if (name == "multiply") {
    unsigned digits = 0;
    for (DecimalType operand : operands)
      digits += operand.getPrecision();
    return digits;
  }
  if (name != "add" && name != "subtract")
    return std::nullopt;
  // The widest whole part at the finest scale, and a digit for the carry.
  unsigned whole = 0, scale = 0;
  for (DecimalType operand : operands) {
    whole = std::max(whole, operand.getPrecision() - operand.getScale());
    scale = std::max(scale, operand.getScale());
  }
  return whole + scale + 1;
}

//===----------------------------------------------------------------------===//
// DictStringType
//===----------------------------------------------------------------------===//

LogicalResult DictStringType::verify(function_ref<InFlightDiagnostic()> emitError,
                                     StringRef domain) {
  // The domain is the only thing that says which codes these are, so a
  // column without one could not be read.
  if (domain.empty())
    return emitError() << "expected the name of a dictionary domain, got an empty one";
  return success();
}

//===----------------------------------------------------------------------===//
// NullableType
//===----------------------------------------------------------------------===//

LogicalResult NullableType::verify(function_ref<InFlightDiagnostic()> emitError, Type valueType) {
  if (!isScalarType(valueType))
    return emitError() << "expected a scalar type to make nullable, got " << valueType;
  return success();
}

//===----------------------------------------------------------------------===//
// RelationType
//===----------------------------------------------------------------------===//

/// Parses `<T1, ..., Tn>`, including the empty `<>`.
static ParseResult parseFieldTypes(AsmParser &parser, SmallVectorImpl<Type> &fieldTypes) {
  if (parser.parseLess())
    return failure();
  if (succeeded(parser.parseOptionalGreater()))
    return success();
  do {
    Type fieldType;
    if (parser.parseType(fieldType))
      return failure();
    fieldTypes.push_back(fieldType);
  } while (succeeded(parser.parseOptionalComma()));
  return parser.parseGreater();
}

Type RelationType::parse(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  SmallVector<Type> fieldTypes;
  if (parseFieldTypes(parser, fieldTypes))
    return {};
  return parser.getChecked<RelationType>(loc, parser.getContext(), fieldTypes);
}

void RelationType::print(AsmPrinter &printer) const {
  printer << '<';
  llvm::interleaveComma(getFieldTypes(), printer);
  printer << '>';
}

LogicalResult RelationType::verify(function_ref<InFlightDiagnostic()> emitError,
                                   ArrayRef<Type> fieldTypes) {
  for (auto [position, fieldType] : llvm::enumerate(fieldTypes))
    if (!isFieldType(fieldType))
      return emitError() << "field " << position
                         << " must be a scalar type, optionally nullable, got " << fieldType;
  return success();
}

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

void MeldDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "meld/Dialect/Meld/IR/MeldTypes.cpp.inc"
      >();
}
