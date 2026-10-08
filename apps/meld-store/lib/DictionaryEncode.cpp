//===- DictionaryEncode.cpp - A table's strings as codes ------------------===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meldstore/DictionaryEncode.h"

#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/Dictionary.h"

#include <arrow/api.h>
#include <arrow/csv/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>

using namespace llvm;

namespace {

/// The codes of `strings`, which are the column as it was read.
arrow::Result<std::shared_ptr<arrow::ChunkedArray>>
encodeColumn(const arrow::ChunkedArray &strings, const meldstore::FixtureDictionary &dictionary) {
  arrow::Int32Builder codes;
  ARROW_RETURN_NOT_OK(codes.Reserve(strings.length()));

  for (const std::shared_ptr<arrow::Array> &chunk : strings.chunks()) {
    const auto &values = static_cast<const arrow::StringArray &>(*chunk);
    for (int64_t row = 0; row != values.length(); ++row) {
      if (values.IsNull(row)) {
        ARROW_RETURN_NOT_OK(codes.AppendNull());
        continue;
      }
      std::string_view value = values.GetView(row);
      int32_t code = dictionary.encode(value);
      if (code == mlir::meld::notInDictionary)
        return arrow::Status::Invalid("the domain '", std::string_view(dictionary.domain()),
                                      "' has no string '", value, "'");
      ARROW_RETURN_NOT_OK(codes.Append(code));
    }
  }

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> encoded, codes.Finish());
  return std::make_shared<arrow::ChunkedArray>(std::move(encoded));
}

} // namespace

arrow::Status meldstore::dictionaryEncode(StringRef path, ArrayRef<EncodedColumn> columns,
                                          const FixtureStore &store, StringRef out) {
  // The sniffer would read a column of digits as numbers and one of `A` and
  // `N` as text, and which of those a domain's strings look like is not
  // this file's business. What is being encoded is text.
  arrow::csv::ConvertOptions convertOptions = arrow::csv::ConvertOptions::Defaults();
  for (const EncodedColumn &column : columns)
    convertOptions.column_types[column.name] = arrow::utf8();

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::io::ReadableFile> file,
                        arrow::io::ReadableFile::Open(path.str()));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::csv::TableReader> reader,
                        arrow::csv::TableReader::Make(arrow::io::default_io_context(), file,
                                                      arrow::csv::ReadOptions::Defaults(),
                                                      arrow::csv::ParseOptions::Defaults(),
                                                      convertOptions));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> table, reader->Read());

  for (const EncodedColumn &column : columns) {
    int index = table->schema()->GetFieldIndex(column.name);
    if (index < 0)
      return arrow::Status::Invalid(path.str(), " has no column '", column.name, "'");

    const FixtureDictionary *dictionary = store.find(column.domain);
    if (!dictionary)
      return arrow::Status::Invalid("the storage holds no domain '", column.domain, "'");

    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ChunkedArray> codes,
                          encodeColumn(*table->column(index), *dictionary));

    std::shared_ptr<arrow::Field> field =
        table->field(index)
            ->WithType(arrow::int32())
            ->WithMetadata(arrow::key_value_metadata({std::string(mlir::meld::dictionaryDomainKey)},
                                                     {column.domain}));
    ARROW_ASSIGN_OR_RAISE(table, table->SetColumn(index, std::move(field), std::move(codes)));
  }

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::io::FileOutputStream> output,
                        arrow::io::FileOutputStream::Open(out.str()));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ipc::RecordBatchWriter> writer,
                        arrow::ipc::MakeFileWriter(output, table->schema()));
  ARROW_RETURN_NOT_OK(writer->WriteTable(*table));
  ARROW_RETURN_NOT_OK(writer->Close());
  return output->Close();
}
