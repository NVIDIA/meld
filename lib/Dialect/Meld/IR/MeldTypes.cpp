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
  return isa<DateType, TimestampType>(type);
}

bool mlir::meld::isFieldType(Type type) {
  if (auto nullableType = dyn_cast<NullableType>(type))
    return isScalarType(nullableType.getValueType());
  return isScalarType(type);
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
// RowType and RelationType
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

static void printFieldTypes(AsmPrinter &printer, ArrayRef<Type> fieldTypes) {
  printer << '<';
  llvm::interleaveComma(fieldTypes, printer);
  printer << '>';
}

static LogicalResult verifyFieldTypes(function_ref<InFlightDiagnostic()> emitError,
                                      ArrayRef<Type> fieldTypes) {
  for (auto [position, fieldType] : llvm::enumerate(fieldTypes))
    if (!isFieldType(fieldType))
      return emitError() << "field " << position
                         << " must be a scalar type, optionally nullable, got " << fieldType;
  return success();
}

Type RowType::parse(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  SmallVector<Type> fieldTypes;
  if (parseFieldTypes(parser, fieldTypes))
    return {};
  return parser.getChecked<RowType>(loc, parser.getContext(), fieldTypes);
}

void RowType::print(AsmPrinter &printer) const { printFieldTypes(printer, getFieldTypes()); }

LogicalResult RowType::verify(function_ref<InFlightDiagnostic()> emitError,
                              ArrayRef<Type> fieldTypes) {
  return verifyFieldTypes(emitError, fieldTypes);
}

Type RelationType::parse(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  SmallVector<Type> fieldTypes;
  if (parseFieldTypes(parser, fieldTypes))
    return {};
  return parser.getChecked<RelationType>(loc, parser.getContext(), fieldTypes);
}

void RelationType::print(AsmPrinter &printer) const { printFieldTypes(printer, getFieldTypes()); }

LogicalResult RelationType::verify(function_ref<InFlightDiagnostic()> emitError,
                                   ArrayRef<Type> fieldTypes) {
  return verifyFieldTypes(emitError, fieldTypes);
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
