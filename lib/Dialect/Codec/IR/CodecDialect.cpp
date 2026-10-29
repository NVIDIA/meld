//===- CodecDialect.cpp - The codec dialect ---------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Codec/IR/CodecDialect.h"

#include "meld/Dialect/Codec/IR/CodecOps.h"
#include "meld/Dialect/Codec/IR/CodecTypes.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"

using namespace mlir;
using namespace mlir::meld::codec;

#include "meld/Dialect/Codec/IR/CodecDialect.cpp.inc"

void CodecDialect::initialize() {
  registerTypes();
  registerOps();
}

LogicalResult CodecDialect::verifyOperationAttribute(Operation *op, NamedAttribute attribute) {
  if (attribute.getName() != getSchemesAttrName())
    return op->emitError() << "has no attribute '" << attribute.getName().getValue()
                           << "' of the codec dialect";

  auto schemes = dyn_cast<DictionaryAttr>(attribute.getValue());
  if (!schemes)
    return op->emitError() << "'" << getSchemesAttrName()
                           << "' is a dictionary from column names to schemes";
  for (NamedAttribute column : schemes)
    if (!isa<FlatSymbolRefAttr>(column.getValue()))
      return op->emitError() << "'" << getSchemesAttrName() << "' names column '"
                             << column.getName().getValue() << "' a scheme by symbol, not "
                             << column.getValue();
  return success();
}
