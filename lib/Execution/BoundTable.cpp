//===- BoundTable.cpp - The tables a plan is run over -----------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/BoundTable.h"

#include "meld/Execution/ArrowCompute.h"
#include "meld/Support/Fatal.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/util/bit_util.h>
#include <arrow/util/bitmap_ops.h>

using namespace mlir;
using namespace mlir::meld;

DataBuffer DataBuffer::from(int64_t offset) const {
  DataBuffer sliced = *this;
  if (offset == 0 || !data)
    return sliced;
  sliced.data = static_cast<const uint8_t *>(data) + offset;
  sliced.bytes = std::max<int64_t>(bytes - offset, 0);
  return sliced;
}

DataBuffer DataBuffer::host(std::shared_ptr<arrow::Buffer> buffer) {
  if (!buffer)
    return {};
  DataBuffer wrapped;
  wrapped.data = buffer->data();
  wrapped.bytes = buffer->size();
  wrapped.owner = std::move(buffer);
  return wrapped;
}

DataBuffer DataBuffer::device(const void *data, int64_t bytes, std::shared_ptr<const void> owner) {
  return DataBuffer{data, bytes, Residence::Device, std::move(owner)};
}

namespace {

bool chunkOnDevice(const ColumnChunk &chunk) {
  return chunk.values.onDevice() || chunk.validity.onDevice() ||
         llvm::any_of(chunk.channels,
                      [](const EncodedChannel &channel) { return channel.buffer.onDevice(); });
}

/// The bytes a value of `type` takes, a boolean's being a bit, or nothing
/// for a type that is not of a fixed width.
std::optional<int64_t> bitsOf(const arrow::DataType &type) {
  if (type.id() == arrow::Type::BOOL)
    return 1;
  if (!arrow::is_fixed_width(type.id()))
    return std::nullopt;
  return static_cast<const arrow::FixedWidthType &>(type).bit_width();
}

} // namespace

bool BoundColumn::onDevice() const { return llvm::any_of(chunks, chunkOnDevice); }

int64_t BoundColumn::rows() const {
  int64_t total = 0;
  for (const ColumnChunk &chunk : chunks)
    total += chunk.rows;
  return total;
}

arrow::Result<int64_t> BoundColumn::nullCount() const {
  int64_t total = 0;
  for (const ColumnChunk &chunk : chunks) {
    if (!chunk.validity.present())
      continue;
    if (chunk.nullCount >= 0) {
      total += chunk.nullCount;
      continue;
    }
    if (chunk.validity.onDevice())
      return arrow::Status::Invalid("column '", field->name(),
                                    "' has validity on the GPU and no count of its NULLs");
    total += chunk.rows -
             arrow::internal::CountSetBits(static_cast<const uint8_t *>(chunk.validity.data),
                                           chunk.offset, chunk.rows);
  }
  return total;
}

std::shared_ptr<arrow::Schema> BoundTable::schema() const {
  arrow::FieldVector fields;
  for (const BoundColumn &column : columns)
    fields.push_back(column.field);
  return arrow::schema(std::move(fields), metadata);
}

const BoundColumn *BoundTable::column(StringRef name) const {
  for (const BoundColumn &column : columns)
    if (column.field->name() == name)
      return &column;
  return nullptr;
}

bool BoundTable::onDevice() const {
  return llvm::any_of(columns, [](const BoundColumn &column) { return column.onDevice(); });
}

bool BoundTable::encoded() const {
  return llvm::any_of(columns, [](const BoundColumn &column) { return column.encoded(); });
}

arrow::Result<BoundTable> BoundTable::fromArrow(const arrow::Table &table) {
  BoundTable bound;
  bound.rows = table.num_rows();
  bound.metadata = table.schema()->metadata();
  for (int index = 0; index < table.num_columns(); ++index) {
    BoundColumn column;
    column.field = table.field(index);
    // A string column is one whatever its offsets are wide enough to reach.
    if (column.field->type()->id() == arrow::Type::LARGE_STRING)
      column.field = column.field->WithType(arrow::utf8());
    for (const auto &array : table.column(index)->chunks()) {
      const arrow::ArrayData &data = *array->data();
      ColumnChunk chunk;
      chunk.rows = data.length;
      chunk.offset = data.offset;
      if (data.buffers.size() > 1)
        chunk.values = DataBuffer::host(data.buffers[1]);
      if (data.type->id() == arrow::Type::STRING || data.type->id() == arrow::Type::LARGE_STRING)
        chunk.channels.push_back(EncodedChannel{DataBuffer::host(data.buffers[2])});
      if (data.type->id() == arrow::Type::LARGE_STRING)
        chunk.offsetBytes = sizeof(int64_t);
      // Arrow leaves the bitmap out when nothing is NULL, and so does a
      // chunk.
      if (!data.buffers.empty() && data.buffers[0] && array->null_count() != 0)
        chunk.validity = DataBuffer::host(data.buffers[0]);
      chunk.nullCount = array->null_count();
      column.chunks.push_back(std::move(chunk));
    }
    bound.columns.push_back(std::move(column));
  }
  return bound;
}

arrow::Result<std::shared_ptr<arrow::Table>> BoundTable::toArrow() const {
  arrow::ChunkedArrayVector arrays;
  for (const BoundColumn &column : columns) {
    if (column.encoded() || column.onDevice())
      return arrow::Status::NotImplemented("column '", column.field->name(),
                                           "' is not a plain column in this machine's memory");
    arrow::ArrayVector chunks;
    for (const ColumnChunk &chunk : column.chunks) {
      // Wrapped rather than copied; the wrapper holds what owns the bytes.
      auto wrap = [](const DataBuffer &buffer) -> std::shared_ptr<arrow::Buffer> {
        if (!buffer.present())
          return nullptr;
        struct ArrowBufferOwner : arrow::Buffer {
          ArrowBufferOwner(const DataBuffer &buffer)
              : arrow::Buffer(static_cast<const uint8_t *>(buffer.data), buffer.bytes),
                owner(buffer.owner) {}
          std::shared_ptr<const void> owner;
        };
        return std::make_shared<ArrowBufferOwner>(buffer);
      };
      arrow::BufferVector buffers{wrap(chunk.validity), wrap(chunk.values)};
      for (const EncodedChannel &channel : chunk.channels)
        buffers.push_back(wrap(channel.buffer));
      bool wide = chunk.offsetBytes == sizeof(int64_t);
      std::shared_ptr<arrow::Array> array = arrow::MakeArray(arrow::ArrayData::Make(
          wide ? arrow::large_utf8() : column.field->type(), chunk.rows, std::move(buffers),
          chunk.validity.present() ? chunk.nullCount : 0, chunk.offset));
      // Arrow's chunks of one column are all of its one type.
      if (wide) {
        ARROW_RETURN_NOT_OK(initializeCompute());
        ARROW_ASSIGN_OR_RAISE(arrow::Datum narrowed,
                              arrow::compute::Cast(array, column.field->type()));
        array = narrowed.make_array();
      }
      chunks.push_back(std::move(array));
    }
    if (chunks.empty()) {
      ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> empty,
                            arrow::MakeEmptyArray(column.field->type()));
      chunks.push_back(std::move(empty));
    }
    arrays.push_back(std::make_shared<arrow::ChunkedArray>(std::move(chunks)));
  }
  return arrow::Table::Make(schema(), std::move(arrays), rows);
}

arrow::Result<BoundColumn> mlir::meld::deviceColumn(std::shared_ptr<arrow::Field> field,
                                                    int64_t rows, DataBuffer values,
                                                    DataBuffer validity, int64_t nullCount) {
  if (!values.onDevice() || (validity.present() && !validity.onDevice()))
    return arrow::Status::Invalid("column '", field->name(), "' is bound as on the GPU and is not");
  BoundColumn column;
  column.field = std::move(field);
  ColumnChunk chunk;
  chunk.rows = rows;
  chunk.values = std::move(values);
  chunk.validity = std::move(validity);
  chunk.nullCount = chunk.validity.present() ? nullCount : 0;
  column.chunks.push_back(std::move(chunk));
  return column;
}

arrow::Status mlir::meld::checkBound(const BoundTable &table) {
  for (const BoundColumn &column : table.columns) {
    const std::string &name = column.field->name();
    if (column.rows() != table.rows)
      return arrow::Status::Invalid("column '", name, "' has ", column.rows(),
                                    " rows and its table ", table.rows);
    std::optional<int64_t> bits = bitsOf(*column.field->type());
    for (const ColumnChunk &chunk : column.chunks) {
      int64_t end = chunk.offset + chunk.rows;
      if (chunk.validity.present() && chunk.validity.bytes < arrow::bit_util::BytesForBits(end))
        return arrow::Status::Invalid("column '", name, "' has ", chunk.validity.bytes,
                                      " bytes of validity, fewer than its rows need");
      if (column.field->type()->id() == arrow::Type::STRING) {
        if (chunk.offsetBytes != sizeof(int32_t) && chunk.offsetBytes != sizeof(int64_t))
          return arrow::Status::Invalid("column '", name, "' has offsets of ", chunk.offsetBytes,
                                        " bytes, not of 4 or 8");
        int64_t needed = (end + 1) * chunk.offsetBytes;
        if (chunk.rows > 0 && chunk.values.bytes < needed)
          return arrow::Status::Invalid("column '", name, "' has ", chunk.values.bytes,
                                        " bytes of offsets, not the ", needed, " its rows need");
        if (chunk.channels.size() != 1)
          return arrow::Status::Invalid("string column '", name, "' has no buffer of bytes");
        continue;
      }
      if (column.encoded() || !bits)
        continue;
      if (!chunk.values.present() && chunk.rows > 0)
        return arrow::Status::Invalid("column '", name, "' has no values");
      int64_t needed = arrow::bit_util::BytesForBits(*bits * end);
      if (chunk.values.present() && chunk.values.bytes < needed)
        return arrow::Status::Invalid("column '", name, "' has ", chunk.values.bytes,
                                      " bytes of values, not the ", needed, " its rows need");
    }
  }
  return arrow::Status::OK();
}

BoundTable mlir::meld::selectColumns(const BoundTable &table,
                                     const std::shared_ptr<arrow::Schema> &schema,
                                     const Twine &source) {
  std::string reading = ("reading " + source + ": ").str();
  BoundTable selected;
  selected.rows = table.rows;
  selected.metadata = schema->metadata();

  for (const auto &expected : schema->fields()) {
    const BoundColumn *found = table.column(expected->name());
    if (!found)
      fatal(Twine(reading) + "the plan reads a column '" + expected->name() +
            "' the table does not have");

    // An encoded column is read as the type it decodes to, and stays encoded.
    if (!found->field->type()->Equals(*expected->type()))
      fatal(Twine(reading) + "the plan reads '" + expected->name() + "' as " +
            expected->type()->ToString() + " and the table has it as " +
            found->field->type()->ToString());

    if (!expected->nullable()) {
      auto nulls = found->nullCount();
      if (!nulls.ok())
        fatal(Twine(reading) + nulls.status().message());
      if (*nulls != 0)
        fatal(Twine(reading) + "the plan reads column '" + expected->name() +
              "' as a type with no NULLs, and it has " + Twine(*nulls) + " of them");
    }

    BoundColumn column = *found;
    column.field = expected->WithMetadata(found->field->metadata());
    selected.columns.push_back(std::move(column));
  }
  return selected;
}
