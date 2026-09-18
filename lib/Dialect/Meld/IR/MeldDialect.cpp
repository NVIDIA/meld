//===- MeldDialect.cpp - The meld dialect -----------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Meld/IR/MeldDialect.h"

#include "meld/Dialect/Meld/IR/MeldAttrs.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Dialect/Meld/IR/MeldTypes.h"

using namespace mlir;
using namespace mlir::meld;

#include "meld/Dialect/Meld/IR/MeldDialect.cpp.inc"

void MeldDialect::initialize() {
  registerAttributes();
  registerTypes();
  registerOps();
}
