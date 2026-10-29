//===- EncodedColumn.cpp - Encoded columns as Arrow arrays ------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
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

/// The validity of `length` rows from `offset` of `data`, or null when none
/// is NULL.
arrow::Result<std::shared_ptr<arrow::Buffer>> validityOf(const arrow::ArrayData &data,
                                                         int64_t offset, int64_t length) {
  const std::shared_ptr<arrow::Buffer> &bitmap = data.buffers.empty() ? nullptr : data.buffers[0];
  if (!bitmap)
    return nullptr;
  if (offset % 8 == 0)
    return arrow::SliceBuffer(bitmap, offset / 8, arrow::bit_util::BytesForBits(length));
  return arrow::internal::CopyBitmap(arrow::default_memory_pool(), bitmap->data(), offset, length);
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

arrow::Status checkEncodes(codec::SchemeOp scheme, const arrow::DataType &type) {
  if (failed(codec::checkReadable(scheme)))
    return arrow::Status::NotImplemented("scheme @", scheme.getSymName().str(),
                                         " has a codec with no decoder yet");
  unsigned width = scheme.getElementType().getIntOrFloatBitWidth();
  if (!encodesAsInteger(type) || type.bit_width() != static_cast<int>(width))
    return arrow::Status::TypeError("scheme @", scheme.getSymName().str(), " encodes i", width,
                                    ", not ", type.ToString());
  return arrow::Status::OK();
}

/// `makeEncodedArray` past `checkEncodes`, with the scheme already printed.
arrow::Result<std::shared_ptr<arrow::Array>>
makeArray(codec::SchemeOp scheme, const std::string &text,
          std::shared_ptr<arrow::DataType> valueType, int64_t rows,
          std::vector<std::shared_ptr<arrow::Buffer>> buffers,
          std::shared_ptr<arrow::Buffer> validity, int64_t nullCount) {
  if (rows < 0)
    return arrow::Status::Invalid("an encoded array of ", rows, " rows");
  SmallVector<codec::ChannelBuffer> layout = codec::channelBuffersOf(scheme);
  if (buffers.size() != layout.size())
    return arrow::Status::Invalid("scheme @", scheme.getSymName().str(), " stores ", layout.size(),
                                  " buffers, not ", buffers.size());

  int64_t chunkRows = scheme.getChunkSize();
  int64_t chunks = (rows + chunkRows - 1) / chunkRows;
  std::vector<EncodedChannel> channels;
  for (auto [buffer, channel] : llvm::zip_equal(buffers, layout)) {
    EncodedChannel bound{std::move(buffer)};
    if (auto perChunk = dyn_cast<codec::PerChunkType>(channel.type))
      bound.bytesPerChunk = perChunk.getElementType().getIntOrFloatBitWidth() / 8;
    else if (auto strided = dyn_cast<codec::StridedType>(channel.type))
      bound.bytesPerRow = strided.getElementType().getIntOrFloatBitWidth() / 8;

    int64_t needed = chunks * bound.bytesPerChunk + rows * bound.bytesPerRow;
    if (!bound.buffer || bound.buffer->size() < needed)
      return arrow::Status::Invalid("'", channel.field.str(), "' of node ", channel.node,
                                    " of scheme @", scheme.getSymName().str(), " holds ",
                                    bound.buffer ? bound.buffer->size() : 0, " bytes, not the ",
                                    needed, " its rows need");
    channels.push_back(std::move(bound));
  }

  if (!validity)
    nullCount = 0;
  else if (validity->size() < arrow::bit_util::BytesForBits(rows))
    return arrow::Status::Invalid("an encoded array's validity holds ", validity->size(),
                                  " bytes, fewer than its ", rows, " rows need");

  auto type =
      std::make_shared<EncodedType>(std::move(valueType), text, chunkRows, std::move(channels));
  return type->MakeArray(arrow::ArrayData::Make(type, rows, {std::move(validity)}, nullCount));
}

arrow::Result<std::shared_ptr<arrow::Array>>
encodeArray(const arrow::Array &array, codec::SchemeOp scheme, const std::string &text) {
  const arrow::ArrayData &data = *array.data();
  unsigned bytes = scheme.getElementType().getIntOrFloatBitWidth() / 8;
  std::vector<uint64_t> values(data.length);
  if (data.length > 0) {
    const uint8_t *from = data.buffers[1]->data() + data.offset * bytes;
    for (auto [index, value] : llvm::enumerate(values))
      std::memcpy(&value, from + index * bytes, bytes);
  }

  ARROW_ASSIGN_OR_RAISE(std::vector<std::shared_ptr<arrow::Buffer>> buffers,
                        Encoder(scheme, data.length).encode(std::move(values)));
  std::shared_ptr<arrow::Buffer> validity;
  if (array.null_count() != 0) {
    ARROW_ASSIGN_OR_RAISE(validity, validityOf(data, data.offset, data.length));
  }
  return makeArray(scheme, text, array.type(), data.length, std::move(buffers), std::move(validity),
                   array.null_count());
}

} // namespace

EncodedType::EncodedType(std::shared_ptr<arrow::DataType> valueType, std::string scheme,
                         int64_t chunkRows, std::vector<EncodedChannel> channels)
    : arrow::ExtensionType(arrow::struct_({})), valueType_(std::move(valueType)),
      scheme_(std::move(scheme)), chunkRows_(chunkRows), channels_(std::move(channels)) {}

std::string EncodedType::ToString(bool) const {
  return "extension<" + std::string(extensionName) + "<" + valueType_->ToString() + ", chunk " +
         std::to_string(chunkRows_) + ">>";
}

bool EncodedType::ExtensionEquals(const arrow::ExtensionType &other) const {
  if (other.extension_name() != extensionName)
    return false;
  const auto &encoded = static_cast<const EncodedType &>(other);
  return valueType_->Equals(*encoded.valueType_) && scheme_ == encoded.scheme_ &&
         chunkRows_ == encoded.chunkRows_;
}

std::shared_ptr<arrow::Array> EncodedType::MakeArray(std::shared_ptr<arrow::ArrayData> data) const {
  return std::make_shared<arrow::ExtensionArray>(std::move(data));
}

arrow::Result<std::shared_ptr<arrow::DataType>>
EncodedType::Deserialize(std::shared_ptr<arrow::DataType>, const std::string &) const {
  return arrow::Status::NotImplemented("an encoded column's channels are not read through Arrow "
                                       "IPC");
}

const EncodedType *mlir::meld::encodedTypeOf(const arrow::DataType &type) {
  if (type.id() != arrow::Type::EXTENSION)
    return nullptr;
  const auto &extension = static_cast<const arrow::ExtensionType &>(type);
  if (extension.extension_name() != EncodedType::extensionName)
    return nullptr;
  return static_cast<const EncodedType *>(&extension);
}

std::shared_ptr<arrow::DataType>
mlir::meld::decodedTypeOf(const std::shared_ptr<arrow::DataType> &type) {
  const EncodedType *encoded = encodedTypeOf(*type);
  return encoded ? encoded->valueType() : type;
}

arrow::Result<std::shared_ptr<arrow::Array>>
mlir::meld::makeEncodedArray(codec::SchemeOp scheme, std::shared_ptr<arrow::DataType> valueType,
                             int64_t rows, std::vector<std::shared_ptr<arrow::Buffer>> channels,
                             std::shared_ptr<arrow::Buffer> validity, int64_t nullCount) {
  ARROW_RETURN_NOT_OK(checkEncodes(scheme, *valueType));
  return makeArray(scheme, printed(scheme), std::move(valueType), rows, std::move(channels),
                   std::move(validity), nullCount);
}

arrow::Result<std::shared_ptr<arrow::ChunkedArray>>
mlir::meld::encodeColumn(const arrow::ChunkedArray &column, codec::SchemeOp scheme) {
  ARROW_RETURN_NOT_OK(checkEncodes(scheme, *column.type()));
  std::string text = printed(scheme);
  arrow::ArrayVector chunks;
  for (const auto &chunk : column.chunks()) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> encoded, encodeArray(*chunk, scheme, text));
    chunks.push_back(std::move(encoded));
  }
  if (chunks.empty()) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> empty,
                          arrow::MakeEmptyArray(column.type()));
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> encoded, encodeArray(*empty, scheme, text));
    chunks.push_back(std::move(encoded));
  }
  return std::make_shared<arrow::ChunkedArray>(std::move(chunks));
}

arrow::Result<std::shared_ptr<arrow::Array>>
mlir::meld::encodedAtRowZero(const std::shared_ptr<arrow::Array> &array) {
  const arrow::ArrayData &data = *array->data();
  if (data.offset == 0)
    return array;

  const EncodedType &type = *encodedTypeOf(*array->type());
  if (data.offset % type.chunkRows() != 0)
    return arrow::Status::Invalid("a fragment of an encoded column starts at row ", data.offset,
                                  ", which does not start a chunk of ", type.chunkRows(), " rows");

  int64_t chunk = data.offset / type.chunkRows();
  std::vector<EncodedChannel> channels;
  for (const EncodedChannel &channel : type.channels()) {
    int64_t from = chunk * channel.bytesPerChunk + data.offset * channel.bytesPerRow;
    if (from > channel.buffer->size())
      return arrow::Status::Invalid("an encoded column's channel ends before row ", data.offset);
    EncodedChannel sliced = channel;
    if (from != 0)
      sliced.buffer = arrow::SliceBuffer(channel.buffer, from);
    channels.push_back(std::move(sliced));
  }

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> validity,
                        validityOf(data, data.offset, data.length));
  int64_t nullCount = validity ? arrow::kUnknownNullCount : 0;
  auto rebased = std::make_shared<EncodedType>(type.valueType(), std::string(type.scheme()),
                                               type.chunkRows(), std::move(channels));
  return rebased->MakeArray(
      arrow::ArrayData::Make(rebased, data.length, {std::move(validity)}, nullCount));
}
