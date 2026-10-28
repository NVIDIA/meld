//===- CodecTypes.cpp - Types in the codec dialect --------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Codec/IR/CodecTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::meld::codec;

#define GET_TYPEDEF_CLASSES
#include "meld/Dialect/Codec/IR/CodecTypes.cpp.inc"

bool mlir::meld::codec::isElementType(Type type) {
  auto intType = dyn_cast<IntegerType>(type);
  if (!intType || !intType.isSignless())
    return false;
  switch (intType.getWidth()) {
  case 8:
  case 16:
  case 32:
  case 64:
  case 128:
    return true;
  default:
    return false;
  }
}

void CodecDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "meld/Dialect/Codec/IR/CodecTypes.cpp.inc"
      >();
}
