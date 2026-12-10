//===- BoundTable.h - The tables a plan is run over -------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What a caller binds to the tables a plan names: columns, plain or encoded
// by a `codec.scheme`, whose buffers are in this process's memory or on the
// GPU. Meld only reads them, and holds what keeps them alive for as long
// as it does.
//
// An Arrow table binds through `BoundTable::fromArrow`, which wraps its
// buffers without copying them. A column already on the card, such as one
// in an RMM buffer, binds through `deviceColumn` and is read where it is.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_BOUNDTABLE_H
#define MELD_EXECUTION_BOUNDTABLE_H

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mlir::meld {

enum class Residence { Host, Device };

/// Bytes a column is read from: where they are, and what keeps them there.
/// `owner` is held for as long as Meld reads them; for an Arrow buffer it
/// is the buffer, for device memory whatever frees it.
struct DataBuffer {
  const void *data = nullptr;
  int64_t bytes = 0;
  Residence where = Residence::Host;
  std::shared_ptr<const void> owner;

  bool present() const { return data != nullptr || owner != nullptr; }
  bool onDevice() const { return where == Residence::Device; }

  /// The bytes from `offset` on, kept alive by the same owner.
  DataBuffer from(int64_t offset) const;

  static DataBuffer host(std::shared_ptr<arrow::Buffer> buffer);
  static DataBuffer device(const void *data, int64_t bytes, std::shared_ptr<const void> owner);
};

/// One buffer of an encoded column, in `codec::channelBuffersOf` order. A
/// fragment starting at chunk `c` and row `r` reads it from byte
/// `c * bytesPerChunk + r * bytesPerRow`; both are zero for a buffer read
/// through offsets, which stay absolute.
struct EncodedChannel {
  DataBuffer buffer;
  int64_t bytesPerChunk = 0;
  int64_t bytesPerRow = 0;
};

/// A run of a column's rows held in one set of buffers.
struct ColumnChunk {
  int64_t rows = 0;
  /// The row the values and validity start at within their buffers, as
  /// Arrow's offset is. Zero for an encoded chunk, which starts a chunk of
  /// its scheme.
  int64_t offset = 0;
  /// Absent for an encoded chunk. A string column's offsets, of which there
  /// is one more than there are rows.
  DataBuffer values;
  /// The bytes of each of a string chunk's offsets: 4, or 8 for one whose
  /// bytes run past where 32-bit offsets reach.
  int64_t offsetBytes = sizeof(int32_t);
  /// Absent when no row is NULL.
  DataBuffer validity;
  /// Negative where unknown. A device chunk with validity bound to a run
  /// has to say; an answer a run leaves on the GPU does not.
  int64_t nullCount = -1;
  /// An encoded chunk's channels; a string chunk's bytes, as one channel
  /// read through its offsets; and nothing for any other.
  std::vector<EncodedChannel> channels;
};

struct ColumnEncoding {
  /// The `codec.scheme` op, printed.
  std::string scheme;
  int64_t chunkRows = 0;
};

struct BoundColumn {
  /// The name, the type the column reads as (decoded, for an encoded one),
  /// and the metadata a group table may read.
  std::shared_ptr<arrow::Field> field;
  std::optional<ColumnEncoding> encoding;
  std::vector<ColumnChunk> chunks;

  bool encoded() const { return encoding.has_value(); }
  bool onDevice() const;
  int64_t rows() const;
  /// NULLs counted, or an error for a device chunk that did not say.
  arrow::Result<int64_t> nullCount() const;
};

struct BoundTable {
  int64_t rows = 0;
  std::vector<BoundColumn> columns;
  std::shared_ptr<const arrow::KeyValueMetadata> metadata;

  /// The table's columns by name, as read: decoded types.
  std::shared_ptr<arrow::Schema> schema() const;
  const BoundColumn *column(StringRef name) const;
  bool onDevice() const;
  bool encoded() const;

  /// `table`'s buffers, uncopied. A `large_utf8` column is bound as a string
  /// column with 64-bit offsets.
  static arrow::Result<BoundTable> fromArrow(const arrow::Table &table);

  /// The plain host columns as an Arrow table, uncopied but for the strings
  /// of a chunk with 64-bit offsets, which are narrowed to 32-bit ones.
  /// Fails on an encoded or device column, or on strings too long to narrow.
  arrow::Result<std::shared_ptr<arrow::Table>> toArrow() const;
};

/// A column of `rows` rows already on the GPU, in one chunk. `validity` is
/// absent when no row is NULL, and `nullCount` says how many are when it is
/// not.
arrow::Result<BoundColumn> deviceColumn(std::shared_ptr<arrow::Field> field, int64_t rows,
                                        DataBuffer values, DataBuffer validity = {},
                                        int64_t nullCount = 0);

/// Checks that every column runs to `table.rows` and that its buffers hold
/// what its rows need.
arrow::Status checkBound(const BoundTable &table);

/// The columns `schema` names out of `table`, in its order, each with the
/// type the plan reads it as and checked against what the plan promised of
/// its NULLs. Nothing is copied.
BoundTable selectColumns(const BoundTable &table, const std::shared_ptr<arrow::Schema> &schema,
                         const Twine &source);

} // namespace mlir::meld

#endif // MELD_EXECUTION_BOUNDTABLE_H
