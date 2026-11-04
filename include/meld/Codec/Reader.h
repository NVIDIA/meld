//===- Reader.h - Reading a row of an encoded column ------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What a scheme's decoder and a unit reading an encoded column share: the
// buffers a scheme's channels are stored in, and the value of a row of a
// chunk of them. Only closed-form codecs are read so far, so a row is read
// alone, with no other row's help, on either target.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CODEC_READER_H
#define MELD_CODEC_READER_H

#include "meld/Dialect/Codec/IR/CodecOps.h"

#include "mlir/IR/Builders.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>

namespace mlir::meld::codec {

/// One buffer of a scheme's channels: a stored codec result, or the
/// per-chunk offsets that come with one.
struct ChannelBuffer {
  int32_t node;
  StringRef field;
  /// The result's type, or `!codec.per_chunk<i32>` for offsets.
  Type type;
};

/// The buffers of `scheme`'s channels, in the order a reader is handed them:
/// codecs by node, a codec's stored results in its own order, each followed
/// by its offsets if it has any.
SmallVector<ChannelBuffer> channelBuffersOf(SchemeOp scheme);

/// Whether every row of `scheme` can be read alone, which is what a tree of
/// closed-form codecs is. Reports the codec that cannot be.
LogicalResult checkReadable(SchemeOp scheme);

/// Whether a column read as `payload` can be stored by a scheme of `element`:
/// at its own type, as a narrower integer each value is sign-extended from,
/// or, for a float, as the integer of its width that holds its bits.
bool decodesTo(Type element, Type payload);

/// `value`, of a scheme's element type, as the `payload` it decodes to.
Value asPayload(OpBuilder &builder, Location loc, Value value, Type payload);

/// Reads rows of a column encoded with a readable scheme, a chunk at a time,
/// in the arith and LLVM dialects. Layouts and arithmetic match Simpatico
/// bit for bit: additions wrap.
class ChunkReader {
public:
  ChunkReader(SchemeOp scheme, OpBuilder &builder, Location loc);

  /// Loads what the chunk numbered `chunk`, an i32, has of each channel:
  /// its per-chunk values, and where its rows start in the others, the
  /// first of which is `chunkStart`, an i64. `buffers` are the pointers to
  /// the channels' buffers, in `channelBuffersOf`'s order.
  void loadChunk(ValueRange buffers, Value chunk, Value chunkStart);

  /// The value of the row at `position`, an i32, within the chunk loaded
  /// last. Of the scheme's element type.
  Value read(Value position);

private:
  /// A channel within the current chunk.
  struct BoundChannel {
    Value pointer;
    /// For words and compact values.
    Value offsets;
    /// The chunk's value of a per-chunk channel, else the chunk's start.
    Value chunkValue;
  };

  Value decode(Value input, Value position);
  Value readBitpack(BitpackOp bitpack, Value position);

  /// `value`, sign-extended to `type`.
  Value constant(Type type, int64_t value);
  Value i32(int64_t value) { return constant(builder.getI32Type(), value); }
  Value i64(int64_t value) { return constant(builder.getI64Type(), value); }

  Value address(Type type, Value base, Value index);

  /// An invariant load, which may use the read-only cache.
  Value load(Type type, Value base, Value index);

  SchemeOp scheme;
  OpBuilder &builder;
  Location loc;
  Type element;
  unsigned width;
  Type pointerType;

  /// Codecs by node, the order of their channels' buffers.
  SmallVector<Operation *> codecs;

  llvm::DenseMap<Value, BoundChannel> channels;
  /// Per bit-packing, the chunk's field mask.
  llvm::DenseMap<Operation *, Value> fieldMasks;
};

} // namespace mlir::meld::codec

#endif // MELD_CODEC_READER_H
