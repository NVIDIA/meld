//===- AnswerDecode.cpp - The strings a root's codes stood for --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/AnswerDecode.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"

#include <arrow/api.h>

#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// `codes` as the strings they stand for, NULL where a code is missing.
arrow::Result<std::shared_ptr<arrow::ChunkedArray>> decodeColumn(const arrow::ChunkedArray &codes,
                                                                 const Dictionary &dictionary) {
  arrow::StringBuilder builder;
  std::vector<std::shared_ptr<arrow::Array>> chunks;
  chunks.reserve(codes.num_chunks());

  for (const std::shared_ptr<arrow::Array> &chunk : codes.chunks()) {
    const auto &values = static_cast<const arrow::Int32Array &>(*chunk);
    ARROW_RETURN_NOT_OK(builder.Resize(values.length()));

    for (int64_t row = 0; row < values.length(); ++row) {
      if (values.IsNull(row)) {
        ARROW_RETURN_NOT_OK(builder.AppendNull());
        continue;
      }
      std::string_view value = dictionary.decode(values.Value(row));
      ARROW_RETURN_NOT_OK(builder.Append(value.data(), static_cast<int32_t>(value.size())));
    }

    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> decoded, builder.Finish());
    chunks.push_back(std::move(decoded));
  }

  return arrow::ChunkedArray::Make(std::move(chunks), arrow::utf8());
}

} // namespace

SmallVector<DecodedColumn> mlir::meld::decodedColumnsOf(RelationType answerType,
                                                        const DictionaryMap &dictionaries) {
  SmallVector<DecodedColumn> columns;
  for (auto [column, fieldType] : llvm::enumerate(answerType.getFieldTypes())) {
    auto codes = dyn_cast<DictStringType>(valueTypeOf(fieldType));
    if (!codes)
      continue;

    auto bound = dictionaries.find(codes.getDomain());
    if (bound == dictionaries.end())
      llvm::report_fatal_error(llvm::Twine("no dictionary bound to domain '") + codes.getDomain() +
                                   "'",
                               /*GenCrashDiag=*/false);

    columns.push_back({static_cast<unsigned>(column), bound->second.get()});
  }
  return columns;
}

arrow::Result<std::shared_ptr<arrow::Table>>
mlir::meld::decodeAnswer(const arrow::Table &table, ArrayRef<DecodedColumn> columns) {
  std::shared_ptr<arrow::Schema> schema = table.schema();
  arrow::ChunkedArrayVector decoded = table.columns();

  for (const DecodedColumn &codes : columns) {
    auto column = static_cast<int>(codes.column);
    ARROW_ASSIGN_OR_RAISE(decoded[column], decodeColumn(*table.column(column), *codes.dictionary));
    ARROW_ASSIGN_OR_RAISE(schema,
                          schema->SetField(column, schema->field(column)->WithType(arrow::utf8())));
  }

  return arrow::Table::Make(std::move(schema), std::move(decoded), table.num_rows());
}
