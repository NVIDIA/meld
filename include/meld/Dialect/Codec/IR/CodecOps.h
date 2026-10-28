//===- CodecOps.h - Operations in the codec dialect -------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_CODEC_IR_CODECOPS_H
#define MELD_DIALECT_CODEC_IR_CODECOPS_H

#include "meld/Dialect/Codec/IR/CodecDialect.h"
#include "meld/Dialect/Codec/IR/CodecTypes.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir::meld::codec {

/// Marks the ops that are codecs, as opposed to the scheme and its terminator.
template <typename ConcreteType>
class CodecTrait : public OpTrait::TraitBase<ConcreteType, CodecTrait> {};

} // namespace mlir::meld::codec

#define GET_OP_CLASSES
#include "meld/Dialect/Codec/IR/CodecOps.h.inc"

#endif // MELD_DIALECT_CODEC_IR_CODECOPS_H
