//===- ColumnStore.cpp - Tables kept on disk as Meld binds them -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meldcolstore/ColumnStore.h"

#include "meld/Execution/EncodedColumn.h"

#include "mlir/IR/Block.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>
#include <arrow/array/concatenate.h>

#include <memory>

using namespace mlir;
using namespace mlir::meld;
using namespace meldcolstore;

namespace json = llvm::json;

namespace {

/// Every buffer in a column's file starts on this boundary, which is what a
/// vectorised read and a copy to a card both want.
constexpr int64_t bufferAlignment = 64;

constexpr const char *manifestName = "manifest.json";

/// The types a store keeps, by the name Arrow gives them.
const std::vector<std::shared_ptr<arrow::DataType>> &storedTypes() {
  static const std::vector<std::shared_ptr<arrow::DataType>> types = {
      arrow::boolean(), arrow::int8(),    arrow::int16(),   arrow::int32(),
      arrow::int64(),   arrow::float32(), arrow::float64(), arrow::date32()};
  return types;
}

std::shared_ptr<arrow::DataType> storedTypeNamed(StringRef name) {
  for (const auto &type : storedTypes())
    if (type->ToString() == name)
      return type;
  return nullptr;
}

std::string pathIn(const std::string &directory, const Twine &name) {
  SmallString<256> path(directory);
  llvm::sys::path::append(path, name);
  return std::string(path);
}

/// A column's buffers as they go into its file, and where each landed.
class ColumnFile {
public:
  explicit ColumnFile(llvm::raw_fd_ostream &out) : out_(out) {}

  /// Appends `buffer` on the next boundary, and says where it is.
  json::Value add(const DataBuffer &buffer) {
    if (!buffer.present())
      return nullptr;
    int64_t padding = llvm::alignTo(written_, bufferAlignment) - written_;
    out_.write_zeros(padding);
    written_ += padding;
    json::Object placed{{"offset", written_}, {"bytes", buffer.bytes}};
    out_.write(static_cast<const char *>(buffer.data), buffer.bytes);
    written_ += buffer.bytes;
    return placed;
  }

private:
  llvm::raw_fd_ostream &out_;
  int64_t written_ = 0;
};

arrow::Status ioError(const Twine &what, std::error_code error) {
  return arrow::Status::IOError(what.str(), ": ", error.message());
}

/// `table` as one chunk a column, every chunk from its first row: what a
/// store keeps, a column being a single run of each of its buffers.
arrow::Result<BoundTable> unchunked(const arrow::Table &table) {
  arrow::ArrayVector arrays;
  for (const auto &column : table.columns()) {
    if (column->num_chunks() == 0) {
      ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> empty,
                            arrow::MakeEmptyArray(column->type()));
      arrays.push_back(std::move(empty));
      continue;
    }
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> joined,
                          arrow::Concatenate(column->chunks()));
    arrays.push_back(std::move(joined));
  }
  return BoundTable::fromArrow(*arrow::Table::Make(table.schema(), arrays, table.num_rows()));
}

json::Object metadataOf(const arrow::Field &field) {
  json::Object metadata;
  if (const auto &held = field.metadata())
    for (int64_t index = 0; index < held->size(); ++index)
      metadata[held->key(index)] = held->value(index);
  return metadata;
}

arrow::Status writeColumn(const std::string &directory, unsigned index, const BoundColumn &column,
                          json::Array &columns) {
  if (!storedTypeNamed(column.field->type()->ToString()))
    return arrow::Status::NotImplemented("a store keeps no column of type ",
                                         column.field->type()->ToString());
  if (column.chunks.size() != 1)
    return arrow::Status::Invalid("column '", column.field->name(), "' is in ",
                                  column.chunks.size(), " chunks, not one");
  const ColumnChunk &chunk = column.chunks.front();

  std::string fileName = "column" + std::to_string(index) + ".bin";
  std::error_code error;
  llvm::raw_fd_ostream out(pathIn(directory, fileName), error);
  if (error)
    return ioError("could not write " + fileName, error);
  ColumnFile file(out);

  json::Object stored{{"name", column.field->name()},
                      {"type", column.field->type()->ToString()},
                      {"nullable", column.field->nullable()},
                      {"metadata", metadataOf(*column.field)},
                      {"rows", chunk.rows},
                      {"nullCount", chunk.nullCount},
                      {"file", fileName}};
  if (column.encoding) {
    stored["scheme"] = column.encoding->scheme;
    json::Array channels;
    for (const EncodedChannel &channel : chunk.channels)
      channels.push_back(file.add(channel.buffer));
    stored["channels"] = std::move(channels);
  } else {
    stored["values"] = file.add(chunk.values);
  }
  stored["validity"] = file.add(chunk.validity);

  out.close();
  if (out.has_error())
    return ioError("could not write " + fileName, out.error());
  columns.push_back(std::move(stored));
  return arrow::Status::OK();
}

/// A buffer the manifest places in `file`, held by the mapping of it.
arrow::Result<DataBuffer> bufferAt(const json::Value *placed,
                                   const std::shared_ptr<llvm::MemoryBuffer> &file,
                                   StringRef what) {
  if (!placed || placed->getAsNull())
    return DataBuffer{};
  const json::Object *object = placed->getAsObject();
  std::optional<int64_t> offset = object ? object->getInteger("offset") : std::nullopt;
  std::optional<int64_t> bytes = object ? object->getInteger("bytes") : std::nullopt;
  if (!offset || !bytes || *offset < 0 || *bytes < 0)
    return arrow::Status::Invalid("the manifest places ", what.str(), " nowhere");
  if (*offset + *bytes > static_cast<int64_t>(file->getBufferSize()))
    return arrow::Status::Invalid("the manifest places ", what.str(), " past the end of ",
                                  file->getBufferIdentifier().str());
  DataBuffer buffer;
  buffer.data = file->getBufferStart() + *offset;
  buffer.bytes = *bytes;
  buffer.owner = file;
  return buffer;
}

arrow::Result<codec::SchemeOp> parseScheme(StringRef text, MLIRContext &context, Block &parsed) {
  if (failed(parseSourceString(text, &parsed, ParserConfig(&context))))
    return arrow::Status::Invalid("the manifest's scheme does not parse");
  auto schemeOp = dyn_cast<codec::SchemeOp>(parsed.front());
  if (!schemeOp || parsed.getOperations().size() != 1)
    return arrow::Status::Invalid("the manifest's scheme is not one codec.scheme");
  return schemeOp;
}

arrow::Result<BoundColumn> readColumn(const std::string &directory, const json::Object &stored,
                                      MLIRContext &context) {
  std::optional<StringRef> name = stored.getString("name");
  std::optional<StringRef> typeName = stored.getString("type");
  std::optional<StringRef> fileName = stored.getString("file");
  std::optional<int64_t> rows = stored.getInteger("rows");
  std::optional<int64_t> nullCount = stored.getInteger("nullCount");
  if (!name || !typeName || !fileName || !rows || !nullCount)
    return arrow::Status::Invalid("the manifest has a column with no name, type, file or rows");
  std::shared_ptr<arrow::DataType> type = storedTypeNamed(*typeName);
  if (!type)
    return arrow::Status::NotImplemented("a store keeps no column of type ", typeName->str());

  std::vector<std::string> keys;
  std::vector<std::string> values;
  if (const json::Object *metadata = stored.getObject("metadata"))
    for (const auto &[key, value] : *metadata) {
      keys.push_back(key.str());
      values.push_back(value.getAsString().value_or("").str());
    }
  auto field = arrow::field(name->str(), type, stored.getBoolean("nullable").value_or(true),
                            keys.empty() ? nullptr : arrow::key_value_metadata(keys, values));

  auto mapped = llvm::MemoryBuffer::getFile(pathIn(directory, *fileName), /*IsText=*/false,
                                            /*RequiresNullTerminator=*/false,
                                            /*IsVolatile=*/false, llvm::Align(bufferAlignment));
  if (!mapped)
    return ioError("could not read " + *fileName, mapped.getError());
  std::shared_ptr<llvm::MemoryBuffer> file = std::move(*mapped);

  ARROW_ASSIGN_OR_RAISE(DataBuffer validity,
                        bufferAt(stored.get("validity"), file, "a column's validity"));

  if (std::optional<StringRef> schemeText = stored.getString("scheme")) {
    Block parsed;
    ARROW_ASSIGN_OR_RAISE(codec::SchemeOp scheme, parseScheme(*schemeText, context, parsed));
    std::vector<DataBuffer> channels;
    if (const json::Array *placed = stored.getArray("channels"))
      for (const json::Value &channel : *placed) {
        ARROW_ASSIGN_OR_RAISE(DataBuffer buffer, bufferAt(&channel, file, "a channel"));
        channels.push_back(std::move(buffer));
      }
    return makeEncodedColumn(scheme, field, *rows, std::move(channels), std::move(validity),
                             *nullCount);
  }

  ColumnChunk chunk;
  chunk.rows = *rows;
  chunk.nullCount = validity.present() ? *nullCount : 0;
  ARROW_ASSIGN_OR_RAISE(chunk.values, bufferAt(stored.get("values"), file, "a column's values"));
  chunk.validity = std::move(validity);
  BoundColumn column;
  column.field = std::move(field);
  column.chunks.push_back(std::move(chunk));
  return column;
}

} // namespace

arrow::Status meldcolstore::writeStore(const std::string &directory, const std::string &name,
                                       const arrow::Table &table,
                                       const std::vector<ColumnScheme> &schemes) {
  if (std::error_code error = llvm::sys::fs::create_directories(directory))
    return ioError("could not make " + directory, error);

  ARROW_ASSIGN_OR_RAISE(BoundTable bound, unchunked(table));
  for (const ColumnScheme &wanted : schemes) {
    auto column = llvm::find_if(bound.columns, [&](const BoundColumn &column) {
      return column.field->name() == wanted.column;
    });
    if (column == bound.columns.end())
      return arrow::Status::KeyError("the table has no column '", wanted.column, "' to encode");
    ARROW_ASSIGN_OR_RAISE(*column, encodeColumn(*column, wanted.scheme));
  }

  json::Array columns;
  for (auto [index, column] : llvm::enumerate(bound.columns))
    ARROW_RETURN_NOT_OK(writeColumn(directory, index, column, columns));

  json::Object manifest{{"table", name}, {"rows", bound.rows}, {"columns", std::move(columns)}};
  std::error_code error;
  llvm::raw_fd_ostream out(pathIn(directory, manifestName), error);
  if (error)
    return ioError("could not write the manifest", error);
  out << llvm::formatv("{0:2}", json::Value(std::move(manifest))) << "\n";
  out.close();
  if (out.has_error())
    return ioError("could not write the manifest", out.error());
  return arrow::Status::OK();
}

arrow::Result<StoredTable> meldcolstore::readStore(const std::string &directory,
                                                   MLIRContext &context) {
  auto text = llvm::MemoryBuffer::getFile(pathIn(directory, manifestName), /*IsText=*/true);
  if (!text)
    return ioError("could not read the manifest of " + directory, text.getError());
  llvm::Expected<json::Value> parsed = json::parse((*text)->getBuffer());
  if (!parsed)
    return arrow::Status::Invalid("the manifest is not JSON: ", llvm::toString(parsed.takeError()));

  const json::Object *manifest = parsed->getAsObject();
  std::optional<StringRef> name = manifest ? manifest->getString("table") : std::nullopt;
  std::optional<int64_t> rows = manifest ? manifest->getInteger("rows") : std::nullopt;
  const json::Array *columns = manifest ? manifest->getArray("columns") : nullptr;
  if (!name || !rows || !columns)
    return arrow::Status::Invalid("the manifest names no table, rows or columns");

  StoredTable stored{name->str(), {}};
  stored.table.rows = *rows;
  for (const json::Value &column : *columns) {
    const json::Object *object = column.getAsObject();
    if (!object)
      return arrow::Status::Invalid("the manifest has a column that is not an object");
    auto read = readColumn(directory, *object, context);
    if (!read.ok())
      return read.status().WithMessage("column '", object->getString("name").value_or("?").str(),
                                       "': ", read.status().message());
    stored.table.columns.push_back(std::move(*read));
  }
  ARROW_RETURN_NOT_OK(checkBound(stored.table));
  return stored;
}
