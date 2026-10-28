//===- CodecOps.cpp - Operations in the codec dialect -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Codec/IR/CodecOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

#include "llvm/ADT/DenseMap.h"

using namespace mlir;
using namespace mlir::meld::codec;

#define GET_OP_CLASSES
#include "meld/Dialect/Codec/IR/CodecOps.cpp.inc"

void CodecDialect::registerOps() {
  addOperations<
#define GET_OP_LIST
#include "meld/Dialect/Codec/IR/CodecOps.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// Codecs
//===----------------------------------------------------------------------===//

namespace {

/// The element type of a codec's input, or null after an error.
Type streamElementType(Value input, std::optional<Location> location) {
  auto strided = dyn_cast<StridedType>(input.getType());
  if (!strided) {
    (void)emitOptionalError(location, "a codec encodes a !codec.strided, not ", input.getType());
    return {};
  }
  return strided.getElementType();
}

} // namespace

LogicalResult BitpackOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                                          Adaptor adaptor, SmallVectorImpl<Type> &results) {
  Type element = streamElementType(adaptor.getInput(), location);
  if (!element)
    return failure();
  results.push_back(PerChunkType::get(context, element));
  results.push_back(PerChunkType::get(context, IntegerType::get(context, 8)));
  results.push_back(WordsType::get(context));
  return success();
}

LogicalResult ForOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                                      Adaptor adaptor, SmallVectorImpl<Type> &results) {
  Type element = streamElementType(adaptor.getInput(), location);
  if (!element)
    return failure();
  results.push_back(PerChunkType::get(context, element));
  results.push_back(StridedType::get(context, element));
  return success();
}

LogicalResult ZigzagOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                                         Adaptor adaptor, SmallVectorImpl<Type> &results) {
  Type element = streamElementType(adaptor.getInput(), location);
  if (!element)
    return failure();
  results.push_back(StridedType::get(context, element));
  return success();
}

LogicalResult RawOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                                      Adaptor adaptor, SmallVectorImpl<Type> &results) {
  Type element = streamElementType(adaptor.getInput(), location);
  if (!element)
    return failure();
  results.push_back(CompactType::get(context, element));
  return success();
}

//===----------------------------------------------------------------------===//
// SchemeOp
//===----------------------------------------------------------------------===//

LogicalResult SchemeOp::verifyRegions() {
  Type element = getElementType();
  if (!isElementType(element))
    return emitOpError("compresses integers of 8, 16, 32, 64 or 128 bits, not ") << element;

  // Bit positions within a chunk are 32-bit, so 2^20 rows of 128 bits at most.
  if (getChunkSize() > (1 << 20))
    return emitOpError("has chunks of at most 1048576 rows, not ") << getChunkSize();

  Block &body = getBody().front();
  if (body.getNumArguments() != 1 ||
      body.getArgument(0).getType() != StridedType::get(getContext(), element))
    return emitOpError("has one argument, the column, of type ")
           << StridedType::get(getContext(), element);

  auto channels = dyn_cast<ChannelsOp>(body.getTerminator());
  if (!channels)
    return emitOpError("ends in codec.channels");

  // A tree: the column and every codec result are used exactly once.
  BlockArgument column = getColumn();
  if (!column.hasOneUse() || isa<ChannelsOp>(*column.getUsers().begin()))
    return emitOpError("encodes its column with exactly one codec");

  llvm::DenseMap<int32_t, Operation *> nodes;
  for (Operation &op : body.without_terminator()) {
    if (!op.hasTrait<CodecTrait>())
      return op.emitOpError("is not a codec, and a scheme holds only codecs");
    auto node = op.getAttrOfType<IntegerAttr>("node").getInt();
    auto [existing, inserted] = nodes.try_emplace(static_cast<int32_t>(node), &op);
    if (!inserted)
      return op.emitOpError("reuses node ")
             << node << ", already given to " << existing->second->getName();
    for (OpResult result : op.getResults()) {
      if (!result.hasOneUse())
        return op.emitOpError("result #")
               << result.getResultNumber() << " is consumed once, by a codec or as a channel";
    }
  }
  return success();
}
