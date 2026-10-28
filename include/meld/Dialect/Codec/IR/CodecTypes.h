//===- CodecTypes.h - Types in the codec dialect ----------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_CODEC_IR_CODECTYPES_H
#define MELD_DIALECT_CODEC_IR_CODECTYPES_H

#include "meld/Dialect/Codec/IR/CodecDialect.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"

#define GET_TYPEDEF_CLASSES
#include "meld/Dialect/Codec/IR/CodecTypes.h.inc"

namespace mlir::meld::codec {

/// Whether `type` is a scheme element type: a signless i8, i16, i32, i64 or
/// i128.
bool isElementType(Type type);

} // namespace mlir::meld::codec

#endif // MELD_DIALECT_CODEC_IR_CODECTYPES_H
