//===- Reader.cpp - Reading a row of an encoded column ----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Codec/Reader.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::meld::codec;

namespace {

/// Channel names of a codec's results, as Simpatico stores them.
SmallVector<StringRef> resultNames(Operation *codec) {
  return TypeSwitch<Operation *, SmallVector<StringRef>>(codec)
      .Case([](BitpackOp) { return SmallVector<StringRef>{"chunk_min", "chunk_bits", "packed"}; })
      .Case([](ForOp) { return SmallVector<StringRef>{"references", "deltas"}; })
      .Case([](ZigzagOp) { return SmallVector<StringRef>{"zigzag"}; })
      .Case([](RawOp) { return SmallVector<StringRef>{"data"}; })
      .Default([](Operation *) { return SmallVector<StringRef>{}; });
}

/// The name of the per-chunk offsets a channel of `type` comes with, if any.
StringRef offsetsName(Type type) {
  if (isa<WordsType>(type))
    return "bp_offsets";
  if (isa<CompactType>(type))
    return "offsets";
  return {};
}

int32_t nodeOf(Operation *codec) {
  return static_cast<int32_t>(codec->getAttrOfType<IntegerAttr>("node").getInt());
}

/// Whether `value` is stored rather than encoded further.
bool isChannel(Value value) { return isa<ChannelsOp>(*value.getUsers().begin()); }

/// The codecs of `scheme`, by node.
SmallVector<Operation *> codecsByNode(SchemeOp scheme) {
  SmallVector<Operation *> codecs;
  for (Operation &op : scheme.getBody().front().without_terminator())
    codecs.push_back(&op);
  llvm::stable_sort(codecs, [](Operation *a, Operation *b) { return nodeOf(a) < nodeOf(b); });
  return codecs;
}

} // namespace

SmallVector<ChannelBuffer> mlir::meld::codec::channelBuffersOf(SchemeOp scheme) {
  SmallVector<ChannelBuffer> buffers;
  for (Operation *codec : codecsByNode(scheme)) {
    int32_t node = nodeOf(codec);
    for (auto [result, name] : llvm::zip_equal(codec->getResults(), resultNames(codec))) {
      if (!isChannel(result))
        continue;
      buffers.push_back({node, name, result.getType()});
      if (StringRef offsets = offsetsName(result.getType()); !offsets.empty())
        buffers.push_back(
            {node, offsets,
             PerChunkType::get(scheme.getContext(), IntegerType::get(scheme.getContext(), 32))});
    }
  }
  return buffers;
}

LogicalResult mlir::meld::codec::checkReadable(SchemeOp scheme) {
  for (Operation &op : scheme.getBody().front().without_terminator())
    if (!isa<BitpackOp, ForOp, ZigzagOp, RawOp>(op))
      return op.emitOpError("has no decoder yet");
  return success();
}

bool mlir::meld::codec::decodesTo(Type element, Type payload) {
  if (element == payload)
    return true;
  auto stored = dyn_cast<IntegerType>(element);
  if (!stored)
    return false;
  if (auto read = dyn_cast<IntegerType>(payload))
    return read.getWidth() > stored.getWidth();
  return isa<FloatType>(payload) && payload.getIntOrFloatBitWidth() == stored.getWidth();
}

Value mlir::meld::codec::asPayload(OpBuilder &builder, Location loc, Value value, Type payload) {
  if (value.getType() == payload)
    return value;
  if (isa<FloatType>(payload))
    return builder.create<arith::BitcastOp>(loc, payload, value);
  return builder.create<arith::ExtSIOp>(loc, payload, value);
}

ChunkReader::ChunkReader(SchemeOp scheme, OpBuilder &builder, Location loc)
    : scheme(scheme), builder(builder), loc(loc), element(scheme.getElementType()),
      width(element.getIntOrFloatBitWidth()),
      pointerType(LLVM::LLVMPointerType::get(scheme.getContext())), codecs(codecsByNode(scheme)) {}

Value ChunkReader::constant(Type type, int64_t value) {
  APInt bits(type.getIntOrFloatBitWidth(), value, /*isSigned=*/true);
  return builder.create<arith::ConstantOp>(loc, builder.getIntegerAttr(type, bits));
}

Value ChunkReader::address(Type type, Value base, Value index) {
  return builder.create<LLVM::GEPOp>(loc, pointerType, type, base, ValueRange{index},
                                     LLVM::GEPNoWrapFlags::inbounds);
}

Value ChunkReader::load(Type type, Value base, Value index) {
  unsigned bytes = type.getIntOrFloatBitWidth() / 8;
  return builder.create<LLVM::LoadOp>(loc, type, address(type, base, index), bytes,
                                      /*isVolatile=*/false, /*isNonTemporal=*/false,
                                      /*isInvariant=*/true);
}

void ChunkReader::loadChunk(ValueRange buffers, Value chunk, Value chunkStart) {
  Type i32Type = builder.getI32Type();
  Type fieldType = builder.getIntegerType(std::max(width, 32u));

  channels.clear();
  fieldMasks.clear();
  auto next = buffers.begin();
  for (Operation *codec : codecs) {
    for (Value value : codec->getResults()) {
      if (!isChannel(value))
        continue;
      BoundChannel bound;
      bound.pointer = *next++;
      Type type = value.getType();
      if (auto perChunk = dyn_cast<PerChunkType>(type)) {
        bound.chunkValue = load(perChunk.getElementType(), bound.pointer, chunk);
      } else if (isa<StridedType>(type)) {
        bound.chunkValue = address(element, bound.pointer, chunkStart);
      } else {
        bound.offsets = *next++;
        Value offset = load(i32Type, bound.offsets, chunk);
        Type unit = isa<WordsType>(type) ? i32Type : element;
        bound.chunkValue = address(unit, bound.pointer, offset);
      }
      channels[value] = bound;
    }
  }

  // The low `bits` bits, or none for zero bits. The shift stays below the
  // type's width.
  for (Operation *codec : codecs) {
    auto bitpack = dyn_cast<BitpackOp>(codec);
    if (!bitpack)
      continue;
    Value bits =
        builder.create<arith::ExtUIOp>(loc, fieldType, channels[bitpack.getChunkBits()].chunkValue);
    unsigned fieldWidth = fieldType.getIntOrFloatBitWidth();
    Value shift = builder.create<arith::AndIOp>(
        loc, builder.create<arith::SubIOp>(loc, constant(fieldType, fieldWidth), bits),
        constant(fieldType, fieldWidth - 1));
    Value ones = constant(fieldType, -1);
    Value mask = builder.create<arith::ShRUIOp>(loc, ones, shift);
    Value none =
        builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, bits, constant(fieldType, 0));
    fieldMasks[bitpack] = builder.create<arith::SelectOp>(loc, none, constant(fieldType, 0), mask);
  }
}

Value ChunkReader::read(Value position) { return decode(scheme.getColumn(), position); }

/// The value of `input` at `position` in the chunk.
Value ChunkReader::decode(Value input, Value position) {
  Operation *user = *input.getUsers().begin();
  if (isa<ChannelsOp>(user))
    return load(element, channels[input].chunkValue, position);

  return TypeSwitch<Operation *, Value>(user)
      .Case([&](BitpackOp bitpack) { return readBitpack(bitpack, position); })
      .Case([&](ForOp forOp) {
        Value delta = decode(forOp.getDeltas(), position);
        return builder.create<arith::AddIOp>(loc, delta,
                                             channels[forOp.getReferences()].chunkValue);
      })
      .Case([&](ZigzagOp zigzag) {
        // (z >>u 1) ^ -(z & 1)
        Value code = decode(zigzag.getZigzag(), position);
        Value one = constant(element, 1);
        Value half = builder.create<arith::ShRUIOp>(loc, code, one);
        Value sign = builder.create<arith::SubIOp>(loc, constant(element, 0),
                                                   builder.create<arith::AndIOp>(loc, code, one));
        return builder.create<arith::XOrIOp>(loc, half, sign);
      })
      .Case([&](RawOp raw) { return load(element, channels[raw.getData()].chunkValue, position); });
}

/// The chunk's minimum plus the field at `position`. A field of the element's
/// width spans up to 2, 3 or 5 words, all loaded unconditionally: the encoder
/// writes guard words after the last chunk.
Value ChunkReader::readBitpack(BitpackOp bitpack, Value position) {
  Type i32Type = builder.getI32Type();
  Value words = channels[bitpack.getPacked()].chunkValue;
  Value bits =
      builder.create<arith::ExtUIOp>(loc, i32Type, channels[bitpack.getChunkBits()].chunkValue);

  Value bit = builder.create<arith::MulIOp>(loc, position, bits);
  Value word = builder.create<arith::ShRUIOp>(loc, bit, i32(5));
  Value shift = builder.create<arith::AndIOp>(loc, bit, i32(31));
  auto wordAt = [&](int64_t offset) {
    Value index = offset == 0 ? word : builder.create<arith::AddIOp>(loc, word, i32(offset));
    return load(i32Type, words, index);
  };

  Value field;
  if (width <= 32) {
    field = builder.create<LLVM::FshrOp>(loc, i32Type, wordAt(1), wordAt(0), shift);
  } else if (width == 64) {
    Type i64Type = builder.getI64Type();
    Value low = builder.create<arith::ExtUIOp>(
        loc, i64Type, builder.create<LLVM::FshrOp>(loc, i32Type, wordAt(1), wordAt(0), shift));
    Value high = builder.create<arith::ExtUIOp>(
        loc, i64Type, builder.create<LLVM::FshrOp>(loc, i32Type, wordAt(2), wordAt(1), shift));
    field =
        builder.create<arith::OrIOp>(loc, low, builder.create<arith::ShLIOp>(loc, high, i64(32)));
  } else {
    Type i128 = builder.getIntegerType(128);
    Value gathered = constant(i128, 0);
    for (int64_t index = 0; index < 4; ++index) {
      Value part = builder.create<arith::ExtUIOp>(loc, i128, wordAt(index));
      if (index != 0)
        part = builder.create<arith::ShLIOp>(loc, part, constant(i128, 32 * index));
      gathered = builder.create<arith::OrIOp>(loc, gathered, part);
    }
    Value wideShift = builder.create<arith::ExtUIOp>(loc, i128, shift);
    gathered = builder.create<arith::ShRUIOp>(loc, gathered, wideShift);
    // The fifth word contributes only to an unaligned field.
    Value topShift = builder.create<arith::AndIOp>(
        loc, builder.create<arith::SubIOp>(loc, constant(i128, 128), wideShift),
        constant(i128, 127));
    Value top = builder.create<arith::ShLIOp>(
        loc, builder.create<arith::ExtUIOp>(loc, i128, wordAt(4)), topShift);
    Value aligned = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, shift, i32(0));
    top = builder.create<arith::SelectOp>(loc, aligned, constant(i128, 0), top);
    field = builder.create<arith::OrIOp>(loc, gathered, top);
  }

  field = builder.create<arith::AndIOp>(loc, field, fieldMasks[bitpack]);
  if (field.getType() != element)
    field = builder.create<arith::TruncIOp>(loc, element, field);
  return builder.create<arith::AddIOp>(loc, channels[bitpack.getChunkMin()].chunkValue, field);
}
