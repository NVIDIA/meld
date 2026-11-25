//===- EncodedColumn.cpp - Columns encoded by a codec.scheme ----*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/EncodedColumn.h"

#include "meld/Codec/Reader.h"
#include "meld/Dialect/Codec/IR/CodecOps.h"
#include "meld/Dialect/Codec/IR/CodecTypes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>
#include <arrow/util/bitmap_ops.h>

#include <algorithm>
#include <cstring>

using namespace mlir;
using namespace mlir::meld;

namespace {

uint64_t maskOf(unsigned width) { return width == 64 ? ~uint64_t{0} : (uint64_t{1} << width) - 1; }

int64_t signExtend(uint64_t value, unsigned width) {
  unsigned shift = 64 - width;
  return static_cast<int64_t>(value << shift) >> shift;
}

unsigned bitsOf(uint64_t value) {
  unsigned bits = 0;
  for (; value; value >>= 1)
    ++bits;
  return bits;
}

/// `values`, each stored in its low `bytes` bytes.
arrow::Result<std::shared_ptr<arrow::Buffer>> bufferOf(ArrayRef<uint64_t> values, unsigned bytes) {
  ARROW_ASSIGN_OR_RAISE(std::unique_ptr<arrow::Buffer> buffer,
                        arrow::AllocateBuffer(static_cast<int64_t>(values.size()) * bytes));
  uint8_t *out = buffer->mutable_data();
  for (auto [index, value] : llvm::enumerate(values))
    std::memcpy(out + index * bytes, &value, bytes);
  return std::shared_ptr<arrow::Buffer>(std::move(buffer));
}

/// The validity of a host chunk's rows from its first, or absent when none
/// is NULL.
arrow::Result<DataBuffer> validityOf(const ColumnChunk &chunk) {
  if (!chunk.validity.present())
    return DataBuffer{};
  if (chunk.offset % 8 == 0)
    return chunk.validity.from(chunk.offset / 8);
  ARROW_ASSIGN_OR_RAISE(
      std::shared_ptr<arrow::Buffer> copied,
      arrow::internal::CopyBitmap(arrow::default_memory_pool(),
                                  static_cast<const uint8_t *>(chunk.validity.data), chunk.offset,
                                  chunk.rows));
  return DataBuffer::host(std::move(copied));
}

bool isChannel(Value value) { return isa<codec::ChannelsOp>(*value.getUsers().begin()); }

int32_t nodeOf(Operation *codecOp) {
  return static_cast<int32_t>(codecOp->getAttrOfType<IntegerAttr>("node").getInt());
}

/// Runs a scheme's codecs over one array's rows.
class Encoder {
public:
  Encoder(codec::SchemeOp scheme, int64_t rows)
      : scheme(scheme), chunkRows(scheme.getChunkSize()),
        width(scheme.getElementType().getIntOrFloatBitWidth()), rows(rows),
        chunks((rows + chunkRows - 1) / chunkRows) {}

  arrow::Result<std::vector<std::shared_ptr<arrow::Buffer>>> encode(std::vector<uint64_t> column) {
    strided[scheme.getColumn()] = std::move(column);
    for (Operation &op : scheme.getBody().front().without_terminator()) {
      const std::vector<uint64_t> &input = strided[op.getOperand(0)];
      int32_t node = nodeOf(&op);
      arrow::Status status =
          TypeSwitch<Operation *, arrow::Status>(&op)
              .Case([&](codec::ForOp forOp) { return encodeFor(forOp, node, input); })
              .Case([&](codec::ZigzagOp zigzag) {
                std::vector<uint64_t> codes(input.size());
                for (auto [code, value] : llvm::zip_equal(codes, input))
                  code = ((value << 1) ^ static_cast<uint64_t>(signExtend(value, width) >> 63)) &
                         maskOf(width);
                return result(zigzag.getZigzag(), node, "zigzag", std::move(codes));
              })
              .Case([&](codec::BitpackOp bitpack) { return encodeBitpack(bitpack, node, input); })
              .Case([&](codec::RawOp) {
                std::vector<uint64_t> offsets(chunks);
                for (int64_t chunk = 0; chunk < chunks; ++chunk)
                  offsets[chunk] = static_cast<uint64_t>(chunk * chunkRows);
                ARROW_RETURN_NOT_OK(store(node, "data", input, width / 8));
                return store(node, "offsets", offsets, 4);
              })
              .Default([](Operation *other) {
                return arrow::Status::NotImplemented("no encoder for '",
                                                     other->getName().getStringRef().str(), "'");
              });
      ARROW_RETURN_NOT_OK(status);
    }

    std::vector<std::shared_ptr<arrow::Buffer>> buffers;
    for (const codec::ChannelBuffer &buffer : codec::channelBuffersOf(scheme))
      buffers.push_back(stored.lookup(keyOf(buffer.node, buffer.field)));
    return buffers;
  }

private:
  std::pair<int64_t, int64_t> rowsOf(int64_t chunk) const {
    return {chunk * chunkRows, std::min(rows, (chunk + 1) * chunkRows)};
  }

  static std::string keyOf(int32_t node, StringRef field) {
    return (Twine(node) + "." + field).str();
  }

  arrow::Status store(int32_t node, StringRef field, ArrayRef<uint64_t> values, unsigned bytes) {
    ARROW_ASSIGN_OR_RAISE(stored[keyOf(node, field)], bufferOf(values, bytes));
    return arrow::Status::OK();
  }

  /// A strided result, stored when it is a channel and kept for the codec
  /// reading it otherwise.
  arrow::Status result(Value value, int32_t node, StringRef field, std::vector<uint64_t> values) {
    if (isChannel(value))
      return store(node, field, values, width / 8);
    strided[value] = std::move(values);
    return arrow::Status::OK();
  }

  arrow::Status perChunk(Value value, int32_t node, StringRef field, ArrayRef<uint64_t> values) {
    unsigned bytes =
        cast<codec::PerChunkType>(value.getType()).getElementType().getIntOrFloatBitWidth() / 8;
    return store(node, field, values, bytes);
  }

  /// Each chunk's smallest value, as signed, is its reference.
  arrow::Status encodeFor(codec::ForOp forOp, int32_t node, const std::vector<uint64_t> &input) {
    std::vector<uint64_t> references(chunks);
    std::vector<uint64_t> deltas(input.size());
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      auto [first, last] = rowsOf(chunk);
      int64_t least = signExtend(input[first], width);
      for (int64_t row = first; row < last; ++row)
        least = std::min(least, signExtend(input[row], width));
      references[chunk] = static_cast<uint64_t>(least) & maskOf(width);
      for (int64_t row = first; row < last; ++row)
        deltas[row] = (input[row] - references[chunk]) & maskOf(width);
    }
    ARROW_RETURN_NOT_OK(perChunk(forOp.getReferences(), node, "references", references));
    return result(forOp.getDeltas(), node, "deltas", std::move(deltas));
  }

  /// Fields from each chunk's smallest value, as unsigned, least
  /// significant bit first, with guard words after the last chunk.
  arrow::Status encodeBitpack(codec::BitpackOp bitpack, int32_t node,
                              const std::vector<uint64_t> &input) {
    std::vector<uint64_t> minimums(chunks), bits(chunks), offsets(chunks), words;
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      auto [first, last] = rowsOf(chunk);
      uint64_t least = *std::min_element(input.begin() + first, input.begin() + last);
      uint64_t span = 0;
      for (int64_t row = first; row < last; ++row)
        span = std::max(span, (input[row] - least) & maskOf(width));
      unsigned fieldBits = bitsOf(span);

      minimums[chunk] = least;
      bits[chunk] = fieldBits;
      offsets[chunk] = words.size();
      size_t start = words.size();
      words.resize(start + ((last - first) * fieldBits + 31) / 32);
      for (int64_t row = first; row < last; ++row) {
        uint64_t field = (input[row] - least) & maskOf(width);
        uint64_t bit = static_cast<uint64_t>(row - first) * fieldBits;
        for (unsigned done = 0; done < fieldBits;) {
          unsigned at = (bit + done) % 32;
          unsigned take = std::min(32 - at, fieldBits - done);
          words[start + (bit + done) / 32] |= ((field >> done) & maskOf(take)) << at;
          done += take;
        }
      }
    }
    words.resize(words.size() + 4);

    ARROW_RETURN_NOT_OK(perChunk(bitpack.getChunkMin(), node, "chunk_min", minimums));
    ARROW_RETURN_NOT_OK(perChunk(bitpack.getChunkBits(), node, "chunk_bits", bits));
    ARROW_RETURN_NOT_OK(store(node, "packed", words, 4));
    return store(node, "bp_offsets", offsets, 4);
  }

  codec::SchemeOp scheme;
  int64_t chunkRows;
  unsigned width;
  int64_t rows;
  int64_t chunks;
  DenseMap<Value, std::vector<uint64_t>> strided;
  llvm::StringMap<std::shared_ptr<arrow::Buffer>> stored;
};

bool encodesAsInteger(const arrow::DataType &type) {
  switch (type.id()) {
  case arrow::Type::INT8:
  case arrow::Type::INT16:
  case arrow::Type::INT32:
  case arrow::Type::INT64:
  case arrow::Type::UINT8:
  case arrow::Type::UINT16:
  case arrow::Type::UINT32:
  case arrow::Type::UINT64:
  case arrow::Type::DATE32:
  case arrow::Type::DATE64:
  case arrow::Type::TIMESTAMP:
  case arrow::Type::TIME32:
  case arrow::Type::TIME64:
  case arrow::Type::DURATION:
  case arrow::Type::DECIMAL32:
  case arrow::Type::DECIMAL64:
    return true;
  default:
    return false;
  }
}

/// The integers read as signed, and the types stored as them, which a
/// narrower scheme's values are sign-extended to.
bool widensFrom(const arrow::DataType &type) {
  switch (type.id()) {
  case arrow::Type::INT8:
  case arrow::Type::INT16:
  case arrow::Type::INT32:
  case arrow::Type::INT64:
  case arrow::Type::DATE32:
  case arrow::Type::DATE64:
  case arrow::Type::TIMESTAMP:
  case arrow::Type::TIME32:
  case arrow::Type::TIME64:
  case arrow::Type::DURATION:
  case arrow::Type::DECIMAL32:
  case arrow::Type::DECIMAL64:
    return true;
  default:
    return false;
  }
}

std::string printed(codec::SchemeOp scheme) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  scheme->print(stream);
  return text;
}

/// What `codec::decodesTo` admits, for a column of Arrow's `type`.
arrow::Status checkEncodes(codec::SchemeOp scheme, const arrow::DataType &type) {
  if (failed(codec::checkReadable(scheme)))
    return arrow::Status::NotImplemented("scheme @", scheme.getSymName().str(),
                                         " has a codec with no decoder yet");
  int width = static_cast<int>(scheme.getElementType().getIntOrFloatBitWidth());
  bool sameWidth = type.bit_width() == width;
  bool isFloat = type.id() == arrow::Type::FLOAT || type.id() == arrow::Type::DOUBLE;
  if (!((encodesAsInteger(type) || isFloat) && sameWidth) &&
      !(widensFrom(type) && type.bit_width() > width))
    return arrow::Status::TypeError("scheme @", scheme.getSymName().str(), " encodes i", width,
                                    ", not ", type.ToString());
  return arrow::Status::OK();
}

/// A chunk of `rows` rows encoded by `scheme`, past `checkEncodes`.
arrow::Result<ColumnChunk> makeChunk(codec::SchemeOp scheme, int64_t rows,
                                     std::vector<DataBuffer> buffers, DataBuffer validity,
                                     int64_t nullCount) {
  if (rows < 0)
    return arrow::Status::Invalid("an encoded column of ", rows, " rows");
  SmallVector<codec::ChannelBuffer> layout = codec::channelBuffersOf(scheme);
  if (buffers.size() != layout.size())
    return arrow::Status::Invalid("scheme @", scheme.getSymName().str(), " stores ", layout.size(),
                                  " buffers, not ", buffers.size());

  int64_t chunkRows = scheme.getChunkSize();
  int64_t chunks = (rows + chunkRows - 1) / chunkRows;
  ColumnChunk chunk;
  chunk.rows = rows;
  for (auto [buffer, channel] : llvm::zip_equal(buffers, layout)) {
    EncodedChannel bound{std::move(buffer)};
    if (auto perChunk = dyn_cast<codec::PerChunkType>(channel.type))
      bound.bytesPerChunk = perChunk.getElementType().getIntOrFloatBitWidth() / 8;
    else if (auto strided = dyn_cast<codec::StridedType>(channel.type))
      bound.bytesPerRow = strided.getElementType().getIntOrFloatBitWidth() / 8;

    int64_t needed = chunks * bound.bytesPerChunk + rows * bound.bytesPerRow;
    if (!bound.buffer.present() || bound.buffer.bytes < needed)
      return arrow::Status::Invalid("'", channel.field.str(), "' of node ", channel.node,
                                    " of scheme @", scheme.getSymName().str(), " holds ",
                                    bound.buffer.bytes, " bytes, not the ", needed,
                                    " its rows need");
    chunk.channels.push_back(std::move(bound));
  }

  if (!validity.present()) {
    nullCount = 0;
  } else if (validity.bytes < arrow::bit_util::BytesForBits(rows)) {
    return arrow::Status::Invalid("an encoded column's validity holds ", validity.bytes,
                                  " bytes, fewer than its ", rows, " rows need");
  } else if (nullCount < 0 && validity.onDevice()) {
    return arrow::Status::Invalid("an encoded column's validity is on the GPU, and its NULLs "
                                  "are not counted");
  }
  chunk.validity = std::move(validity);
  chunk.nullCount = nullCount;
  return chunk;
}

/// `plain`'s values, of `valueBytes` each, encoded by `scheme`. A value wider
/// than the scheme's type is stored as its low bits, which have to sign-extend
/// back to it unless its row is NULL.
arrow::Result<ColumnChunk> encodeChunk(const ColumnChunk &plain, codec::SchemeOp scheme,
                                       unsigned valueBytes) {
  unsigned width = scheme.getElementType().getIntOrFloatBitWidth();
  unsigned valueWidth = valueBytes * 8;
  const auto *bits = static_cast<const uint8_t *>(plain.validity.data);
  std::vector<uint64_t> values(plain.rows);
  if (plain.rows > 0) {
    const uint8_t *from =
        static_cast<const uint8_t *>(plain.values.data) + plain.offset * valueBytes;
    for (auto [index, value] : llvm::enumerate(values)) {
      uint64_t read = 0;
      std::memcpy(&read, from + index * valueBytes, valueBytes);
      value = read & maskOf(width);
      bool isNull = bits && !arrow::bit_util::GetBit(bits, plain.offset + index);
      if (valueWidth > width && !isNull && signExtend(value, width) != signExtend(read, valueWidth))
        return arrow::Status::Invalid("scheme @", scheme.getSymName().str(), " of i", width,
                                      " cannot store ", signExtend(read, valueWidth), ", at row ",
                                      index);
    }
  }

  ARROW_ASSIGN_OR_RAISE(std::vector<std::shared_ptr<arrow::Buffer>> encoded,
                        Encoder(scheme, plain.rows).encode(std::move(values)));
  std::vector<DataBuffer> buffers;
  for (auto &buffer : encoded)
    buffers.push_back(DataBuffer::host(std::move(buffer)));
  ARROW_ASSIGN_OR_RAISE(DataBuffer validity, validityOf(plain));
  return makeChunk(scheme, plain.rows, std::move(buffers), std::move(validity), plain.nullCount);
}

} // namespace

arrow::Result<BoundColumn> mlir::meld::makeEncodedColumn(codec::SchemeOp scheme,
                                                         std::shared_ptr<arrow::Field> field,
                                                         int64_t rows,
                                                         std::vector<DataBuffer> channels,
                                                         DataBuffer validity, int64_t nullCount) {
  ARROW_RETURN_NOT_OK(checkEncodes(scheme, *field->type()));
  BoundColumn column;
  column.field = std::move(field);
  column.encoding = ColumnEncoding{printed(scheme), scheme.getChunkSize()};
  ARROW_ASSIGN_OR_RAISE(ColumnChunk chunk, makeChunk(scheme, rows, std::move(channels),
                                                     std::move(validity), nullCount));
  column.chunks.push_back(std::move(chunk));
  return column;
}

arrow::Result<BoundColumn> mlir::meld::encodeColumn(const BoundColumn &column,
                                                    codec::SchemeOp scheme) {
  if (column.encoded() || column.onDevice())
    return arrow::Status::Invalid("column '", column.field->name(),
                                  "' is not a plain column in this machine's memory");
  ARROW_RETURN_NOT_OK(checkEncodes(scheme, *column.field->type()));
  unsigned valueBytes = static_cast<unsigned>(column.field->type()->bit_width()) / 8;
  BoundColumn encoded;
  encoded.field = column.field;
  encoded.encoding = ColumnEncoding{printed(scheme), scheme.getChunkSize()};
  for (const ColumnChunk &chunk : column.chunks) {
    ARROW_ASSIGN_OR_RAISE(ColumnChunk made, encodeChunk(chunk, scheme, valueBytes));
    encoded.chunks.push_back(std::move(made));
  }
  if (encoded.chunks.empty()) {
    ARROW_ASSIGN_OR_RAISE(ColumnChunk made, encodeChunk(ColumnChunk{}, scheme, valueBytes));
    encoded.chunks.push_back(std::move(made));
  }
  return encoded;
}
