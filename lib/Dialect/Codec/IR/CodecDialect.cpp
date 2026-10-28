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

using namespace mlir;
using namespace mlir::meld::codec;

#include "meld/Dialect/Codec/IR/CodecDialect.cpp.inc"

void CodecDialect::initialize() {
  registerTypes();
  registerOps();
}
