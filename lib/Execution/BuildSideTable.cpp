//===- BuildSideTable.cpp - A join's build side, as a table -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/BuildSideTable.h"

#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/EncodedColumn.h"

#include "llvm/ADT/STLExtras.h"

#include <arrow/api.h>

#include <optional>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// One key column of one fragment, as the runtime reads it. An array that
/// does not start at row zero is compacted, a unit reading from row zero.
arrow::Result<MeldColumn> keyColumn(std::shared_ptr<arrow::Array> &array) {
  if (encodedTypeOf(*array->type()))
    return arrow::Status::NotImplemented("no pairing on an encoded column on the build side yet");

  if (array->offset() != 0) {
    ARROW_ASSIGN_OR_RAISE(array, arrow::Concatenate({array}));
  }

  auto bytes = valueBytesOf(*array->type());
  if (!bytes)
    return arrow::Status::NotImplemented("no pairing on a column of type ",
                                         array->type()->ToString());

  const arrow::ArrayData &data = *array->data();
  MeldColumn column{nullptr, nullptr, *bytes};
  if (data.buffers.size() > 1 && data.buffers[1])
    column.values = const_cast<void *>(static_cast<const void *>(data.buffers[1]->data()));
  // Arrow leaves the bitmap out when nothing is NULL.
  if (!data.buffers.empty() && data.buffers[0])
    column.validity = const_cast<uint8_t *>(static_cast<const uint8_t *>(data.buffers[0]->data()));
  return column;
}

} // namespace

arrow::Result<BuildSideTable>
BuildSideTable::buildOver(ArrayRef<std::shared_ptr<arrow::RecordBatch>> fragments,
                          ArrayRef<unsigned> keyColumns) {
  auto keyCount = static_cast<int32_t>(keyColumns.size());
  if (keyCount > meldMaxJoinKeys)
    return arrow::Status::NotImplemented("no pairing on ", keyCount,
                                         " columns at once, which is more than the ",
                                         meldMaxJoinKeys, " a row's NULL flags fit in");

  BuildSideTable built;

  // Read by the build and by nothing after it: an array compacted here is
  // not the one a unit goes on to read.
  std::vector<std::shared_ptr<arrow::Array>> keyArrays;
  keyArrays.reserve(fragments.size() * keyColumns.size());

  // Taken before any is filled in: the descriptions below point at them.
  std::vector<MeldColumn> columns(fragments.size() * keyColumns.size());
  SmallVector<MeldJoinFragment> described;
  described.reserve(fragments.size());

  int64_t rows = 0;
  for (auto [index, fragment] : llvm::enumerate(fragments)) {
    if (fragment->num_rows() > meldMaxJoinFragmentRows)
      return arrow::Status::NotImplemented("no pairing against a fragment of ",
                                           fragment->num_rows(), " rows, which is more than the ",
                                           meldMaxJoinFragmentRows, " a row id has room for");

    for (auto [key, column] : llvm::enumerate(keyColumns)) {
      keyArrays.push_back(fragment->column(static_cast<int>(column)));
      ARROW_ASSIGN_OR_RAISE(columns[index * keyColumns.size() + key], keyColumn(keyArrays.back()));
    }
    described.push_back(
        MeldJoinFragment{&columns[index * keyColumns.size()], fragment->num_rows()});
    rows += fragment->num_rows();
  }

  // An empty build side is still probed: it needs a bucket to find empty.
  int64_t buckets = joinTableBuckets(rows);
  built.offsets.resize(buckets + 1);
  built.ids.resize(rows > 0 ? rows : 1);

  JoinTableLayout layout = buildJoinTable(built.offsets.data(), built.ids.data(), buckets, keyCount,
                                          described.data(), static_cast<int64_t>(described.size()));

  built.table = MeldJoinTable{built.offsets.data(), built.ids.data(), buckets, keyCount};
  built.most = layout.mostInABucket;
  built.total = layout.rows;
  built.filled = layout.filledBuckets;
  return built;
}
