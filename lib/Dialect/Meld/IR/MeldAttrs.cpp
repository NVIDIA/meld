//===- MeldAttrs.cpp - Attributes in the meld dialect -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Meld/IR/MeldAttrs.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::meld;

#define GET_ATTRDEF_CLASSES
#include "meld/Dialect/Meld/IR/MeldAttrs.cpp.inc"

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

void MeldDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "meld/Dialect/Meld/IR/MeldAttrs.cpp.inc"
      >();
}
