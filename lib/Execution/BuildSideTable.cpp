//===- BuildSideTable.cpp - A join's build side, as a table -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/BuildSideTable.h"

#include "DeviceKernels.h"

#include "meld/Config.h"

#include "meld/Execution/ArrowTable.h"

#include "llvm/ADT/STLExtras.h"

#include <arrow/api.h>

#include <optional>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Whether every one of `keyColumns` of every one of `fragments` is on the
/// card.
bool keysOnDevice(ArrayRef<const Fragment *> fragments, ArrayRef<unsigned> keyColumns) {
  return llvm::all_of(fragments, [&](const Fragment *fragment) {
    return llvm::all_of(keyColumns, [&](unsigned column) {
      const FragmentColumn &key = fragment->columns[column];
      return key.values.onDevice() && (!key.validity.present() || key.validity.onDevice());
    });
  });
}

/// One key column of one fragment, as the runtime reads it. A column on
/// the GPU is copied here where `held` is given, which keeps the copy for
/// as long as the build.
arrow::Result<MeldColumn> keyColumn(const FragmentColumn &column, const arrow::DataType &type,
                                    std::vector<DataBuffer> *held) {
  if (!column.channels.empty())
    return arrow::Status::NotImplemented("no pairing on an encoded column on the build side yet");

  auto bytes = valueBytesOf(type);
  if (!bytes)
    return arrow::Status::NotImplemented("no pairing on a column of type ", type.ToString());

  auto onHost = [&](const DataBuffer &buffer) -> arrow::Result<const void *> {
    if (!buffer.onDevice() || !held)
      return buffer.data;
#if MELD_ENABLE_CUDA
    ARROW_ASSIGN_OR_RAISE(DataBuffer copied, copyToHostMemory(buffer));
    held->push_back(std::move(copied));
    return held->back().data;
#else
    return arrow::Status::NotImplemented("no GPU to read a build side from");
#endif
  };

  MeldColumn described{nullptr, nullptr, *bytes};
  ARROW_ASSIGN_OR_RAISE(const void *values, onHost(column.values));
  ARROW_ASSIGN_OR_RAISE(const void *validity, onHost(column.validity));
  described.values = const_cast<void *>(values);
  // A fragment leaves the bitmap out when nothing is NULL.
  described.validity = static_cast<uint8_t *>(const_cast<void *>(validity));
  return described;
}

} // namespace

arrow::Result<BuildSideTable> BuildSideTable::buildOver(ArrayRef<const Fragment *> fragments,
                                                        const arrow::Schema &schema,
                                                        ArrayRef<unsigned> keyColumns,
                                                        uint64_t nullSafeKeys,
                                                        DeviceAllocator *card) {
  auto keyCount = static_cast<int32_t>(keyColumns.size());
  if (keyCount > meldMaxJoinKeys)
    return arrow::Status::NotImplemented("no pairing on ", keyCount,
                                         " columns at once, which is more than the ",
                                         meldMaxJoinKeys, " a row's NULL flags fit in");

  BuildSideTable built;
  bool onCard = MELD_ENABLE_CUDA && card && keysOnDevice(fragments, keyColumns);

  // Read by the build and by nothing after it: a column copied here from
  // the GPU is not the one a unit goes on to read.
  std::vector<DataBuffer> held;

  // Taken before any is filled in: the descriptions below point at them.
  std::vector<MeldColumn> columns(fragments.size() * keyColumns.size());
  SmallVector<MeldJoinFragment> described;
  described.reserve(fragments.size());

  int64_t rows = 0;
  for (auto [index, fragment] : llvm::enumerate(fragments)) {
    if (fragment->rows > meldMaxJoinFragmentRows)
      return arrow::Status::NotImplemented("no pairing against a fragment of ", fragment->rows,
                                           " rows, which is more than the ",
                                           meldMaxJoinFragmentRows, " a row id has room for");

    for (auto [key, column] : llvm::enumerate(keyColumns)) {
      ARROW_ASSIGN_OR_RAISE(columns[index * keyColumns.size() + key],
                            keyColumn(fragment->columns[column],
                                      *schema.field(static_cast<int>(column))->type(),
                                      onCard ? nullptr : &held));
    }
    described.push_back(MeldJoinFragment{&columns[index * keyColumns.size()], fragment->rows});
    rows += fragment->rows;
  }

  // An empty build side is still probed: it needs a bucket to find empty.
  int64_t buckets = joinTableBuckets(rows);
  JoinTableLayout layout;
  if (onCard) {
#if MELD_ENABLE_CUDA
    ARROW_ASSIGN_OR_RAISE(JoinTableOnDevice table,
                          buildJoinTableOnDevice(described, keyCount, nullSafeKeys, buckets,
                                                 DeviceWork{card, /*stream=*/nullptr}));
    built.deviceOffsets = std::move(table.bucketOffsets);
    built.deviceIds = std::move(table.rowIds);
    layout = table.layout;
    built.table = MeldJoinTable{static_cast<const int64_t *>(built.deviceOffsets.data),
                                static_cast<const int64_t *>(built.deviceIds.data),
                                buckets,
                                keyCount,
                                nullSafeKeys,
                                rows > 0,
                                rows > layout.rows};
#endif
  } else {
    built.offsets.resize(buckets + 1);
    built.ids.resize(rows > 0 ? rows : 1);
    layout = buildJoinTable(built.offsets.data(), built.ids.data(), buckets, keyCount, nullSafeKeys,
                            described.data(), static_cast<int64_t>(described.size()));
    built.table = MeldJoinTable{
        built.offsets.data(), built.ids.data(), buckets, keyCount, nullSafeKeys, rows > 0,
        rows > layout.rows,
    };
  }
  built.most = layout.mostInABucket;
  built.total = layout.rows;
  built.filled = layout.filledBuckets;
  return built;
}

void BuildSideTable::partOf(const WholeBuildSide &whole) {
  table.holdsRows = whole.holdsRows;
  table.holdsNullKeyRows = whole.holdsNullKeyRows;
}
