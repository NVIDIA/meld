//===- EncodedColumn.h - Encoded columns as Arrow arrays --------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// A column encoded by a `codec.scheme`, bound to a plan as an Arrow array of
// the `meld.encoded` extension type. The array's storage is `struct<>`, which
// gives it its rows and their validity; the scheme and the channel buffers
// are the type's. They live in this process only: Arrow IPC keeps the scheme
// and drops the channels, so reading one back fails.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_ENCODEDCOLUMN_H
#define MELD_EXECUTION_ENCODEDCOLUMN_H

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <arrow/array/data.h>
#include <arrow/extension_type.h>
#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mlir::meld {

namespace codec {
class SchemeOp;
} // namespace codec

/// One buffer of an encoded column, in `codec::channelBuffersOf` order. A
/// fragment starting at chunk `c` and row `r` reads it from byte
/// `c * bytesPerChunk + r * bytesPerRow`; both are zero for a buffer read
/// through offsets, which stay absolute.
struct EncodedChannel {
  std::shared_ptr<arrow::Buffer> buffer;
  int64_t bytesPerChunk = 0;
  int64_t bytesPerRow = 0;
};

class EncodedType : public arrow::ExtensionType {
public:
  static constexpr const char *extensionName = "meld.encoded";

  EncodedType(std::shared_ptr<arrow::DataType> valueType, std::string scheme, int64_t chunkRows,
              std::vector<EncodedChannel> channels);

  /// The type the column decodes to.
  const std::shared_ptr<arrow::DataType> &valueType() const { return valueType_; }

  /// The `codec.scheme` op, printed.
  StringRef scheme() const { return scheme_; }

  int64_t chunkRows() const { return chunkRows_; }

  ArrayRef<EncodedChannel> channels() const { return channels_; }

  std::string extension_name() const override { return extensionName; }
  std::string ToString(bool showMetadata) const override;

  /// Two arrays of one encoded column compare equal, whatever their
  /// channels, so that they make one chunked array.
  bool ExtensionEquals(const arrow::ExtensionType &other) const override;

  std::shared_ptr<arrow::Array> MakeArray(std::shared_ptr<arrow::ArrayData> data) const override;
  std::string Serialize() const override { return scheme_; }
  arrow::Result<std::shared_ptr<arrow::DataType>>
  Deserialize(std::shared_ptr<arrow::DataType> storageType,
              const std::string &serialized) const override;

private:
  std::shared_ptr<arrow::DataType> valueType_;
  std::string scheme_;
  int64_t chunkRows_;
  std::vector<EncodedChannel> channels_;
};

/// `type` as an encoded column's, or null when it is not one.
const EncodedType *encodedTypeOf(const arrow::DataType &type);

/// `type`, or the type it decodes to.
std::shared_ptr<arrow::DataType> decodedTypeOf(const std::shared_ptr<arrow::DataType> &type);

/// An array of `rows` rows of `valueType`, encoded elsewhere by `scheme`.
/// `channels` are in `codec::channelBuffersOf` order, laid out as Meld's
/// encoder lays them out, and each must hold what the rows need of it; words
/// and compact data are read through their offsets, which are not checked.
/// `validity` is null when no row is NULL.
arrow::Result<std::shared_ptr<arrow::Array>>
makeEncodedArray(codec::SchemeOp scheme, std::shared_ptr<arrow::DataType> valueType, int64_t rows,
                 std::vector<std::shared_ptr<arrow::Buffer>> channels,
                 std::shared_ptr<arrow::Buffer> validity,
                 int64_t nullCount = arrow::kUnknownNullCount);

/// `column` encoded by `scheme`, chunk by chunk of it. Each Arrow chunk
/// starts a scheme chunk.
arrow::Result<std::shared_ptr<arrow::ChunkedArray>> encodeColumn(const arrow::ChunkedArray &column,
                                                                 codec::SchemeOp scheme);

/// An encoded array laid out from row zero: its channels sliced at its
/// first chunk, and its validity sliced, or copied when the array does not
/// start at a byte of it. Fails unless the array starts at a chunk.
arrow::Result<std::shared_ptr<arrow::Array>>
encodedAtRowZero(const std::shared_ptr<arrow::Array> &array);

} // namespace mlir::meld

#endif // MELD_EXECUTION_ENCODEDCOLUMN_H
