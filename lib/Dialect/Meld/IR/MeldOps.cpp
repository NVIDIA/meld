//===- MeldOps.cpp - Operations in the meld dialect -------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::meld;

//===----------------------------------------------------------------------===//
// The version directive
//===----------------------------------------------------------------------===//
//
// Substrait states a plan's version as three numbers. They are held as three
// attributes so that no unparsable version can be built, and printed as the
// one string a reader expects.

static ParseResult parseVersion(OpAsmParser &parser, IntegerAttr &majorVersion,
                                IntegerAttr &minorVersion, IntegerAttr &patchVersion) {
  SMLoc loc = parser.getCurrentLocation();
  std::string version;
  if (parser.parseString(&version))
    return failure();

  SmallVector<StringRef> components;
  StringRef(version).split(components, '.');
  if (components.size() < 2 || components.size() > 3)
    return parser.emitError(loc) << "expected a version of the form \"major.minor\" or "
                                    "\"major.minor.patch\", got \""
                                 << version << "\"";

  SmallVector<uint32_t, 3> numbers;
  for (StringRef component : components) {
    uint32_t number = 0;
    if (component.empty() || component.getAsInteger(10, number))
      return parser.emitError(loc)
             << "expected each version component to be a number, got \"" << version << "\"";
    numbers.push_back(number);
  }
  // A version with no patch component means patch 0, which is what Substrait
  // reads an absent patch number as.
  if (numbers.size() == 2)
    numbers.push_back(0);

  Builder builder(parser.getContext());
  majorVersion = builder.getI32IntegerAttr(numbers[0]);
  minorVersion = builder.getI32IntegerAttr(numbers[1]);
  patchVersion = builder.getI32IntegerAttr(numbers[2]);
  return success();
}

static void printVersion(OpAsmPrinter &printer, Operation *, IntegerAttr major, IntegerAttr minor,
                         IntegerAttr patch) {
  printer << '"' << major.getInt() << '.' << minor.getInt() << '.' << patch.getInt() << '"';
}

//===----------------------------------------------------------------------===//
// PlanOp
//===----------------------------------------------------------------------===//

LogicalResult PlanOp::verify() {
  for (Operation &op : getBodyBlock())
    if (!isa<ExtensionUrnOp, FunctionOp>(op))
      return op.emitOpError() << "is not a declaration, so it cannot appear directly in a "
                                 "meld.plan";
  return success();
}

//===----------------------------------------------------------------------===//
// ExtensionUrnOp
//===----------------------------------------------------------------------===//

LogicalResult ExtensionUrnOp::verify() {
  if (getUrn().empty())
    return emitOpError() << "expected a non-empty URN";
  return success();
}

//===----------------------------------------------------------------------===//
// FunctionOp
//===----------------------------------------------------------------------===//

LogicalResult FunctionOp::verify() {
  if (getName().empty())
    return emitOpError() << "expected a non-empty function name";
  return success();
}

LogicalResult FunctionOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (!symbolTable.lookupNearestSymbolFrom<ExtensionUrnOp>(*this, getUrnAttr()))
    return emitOpError() << "'" << getUrn() << "' does not name a meld.extension_urn";
  return success();
}

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "meld/Dialect/Meld/IR/MeldOps.cpp.inc"

void MeldDialect::registerOps() {
  addOperations<
#define GET_OP_LIST
#include "meld/Dialect/Meld/IR/MeldOps.cpp.inc"
      >();
}
