//===- FragmentCache.cpp - Fragment columns kept in memory ------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/FragmentCache.h"

#include "meld/Config.h"
#include "meld/Execution/CudaDevice.h"
#include "meld/Execution/EncodedColumn.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>

#include <unistd.h>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Half of what this machine has, or a gibibyte where it will not say.
///
/// Lower than the share a card keeps of itself, because a card answers a
/// reservation it cannot meet and a host under a kernel that overcommits
/// does not: it hands back memory it has not got and kills the process
/// later, where there is nothing left to give back. So the ceiling here
/// has to be low enough not to be reached by accident, and `makingRoom`
/// covers the allocators that do answer.
int64_t defaultBudget() {
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
  long pages = sysconf(_SC_PHYS_PAGES);
  long bytesPerPage = sysconf(_SC_PAGESIZE);
  if (pages > 0 && bytesPerPage > 0)
    return static_cast<int64_t>(pages) * bytesPerPage / 2;
#endif
  return int64_t{1} << 30;
}

/// What names the copy of one fragment column: the buffers its rows were
/// read out of, which rows of them those were, and what the values are
/// read as, since the buffers do not say.
///
/// The buffers are held and not merely pointed at. The address of a
/// freed buffer is an address the next one may be given, so a key that
/// only pointed could be matched by an unrelated column that landed
/// there, and a cache that answers with the wrong column is worse than
/// no cache. Holding them means a copy keeps its source alive, which
/// costs nothing while a query is reading that source anyway.
struct FragmentColumnKey {
  llvm::SmallVector<std::shared_ptr<arrow::Buffer>, 2> buffers;
  int64_t offset = 0;
  int64_t length = 0;
  arrow::Type::type valueType = arrow::Type::NA;

  bool operator==(const FragmentColumnKey &other) const {
    return buffers == other.buffers && offset == other.offset && length == other.length &&
           valueType == other.valueType;
  }
};

struct HashFragmentColumn {
  size_t operator()(const FragmentColumnKey &key) const {
    llvm::hash_code hash = llvm::hash_combine(key.offset, key.length, key.valueType);
    for (const auto &buffer : key.buffers)
      hash = llvm::hash_combine(hash, buffer.get());
    return static_cast<size_t>(hash);
  }
};

FragmentColumnKey keyOf(const arrow::ArrayData &data) {
  FragmentColumnKey key;
  key.buffers.assign(data.buffers.begin(), data.buffers.end());
  if (const EncodedType *encoded = encodedTypeOf(*data.type))
    for (const EncodedChannel &channel : encoded->channels())
      key.buffers.push_back(channel.buffer);
  key.offset = data.offset;
  key.length = data.length;
  key.valueType = data.type->id();
  return key;
}

/// What this machine's memory holds, for every query in the process.
struct HostResidency {
  LruCache<FragmentColumnKey, arrow::Array, HashFragmentColumn> columns;

  HostResidency() : columns(defaultBudget()) {}
};

llvm::ManagedStatic<HostResidency> resident;

int64_t bytesOf(const arrow::ArrayData &data) {
  int64_t bytes = 0;
  for (const auto &buffer : data.buffers)
    if (buffer)
      bytes += buffer->size();
  return bytes;
}

/// `array` laid out from row zero: itself when it already is, and the
/// copy the cache holds of it when it is not.
arrow::Result<std::shared_ptr<arrow::Array>> atRowZero(const std::shared_ptr<arrow::Array> &array) {
  const arrow::ArrayData &data = *array->data();
  if (data.offset == 0)
    return array;

  // Only a validity bitmap off a byte boundary is copied; the rest are
  // slices of what the array holds.
  if (encodedTypeOf(*data.type))
    return resident->columns.lookupOrMake(
        keyOf(data), [&]() -> arrow::Result<CacheEntry<arrow::Array>> {
          ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> rebased,
                                makingRoom([&] { return encodedAtRowZero(array); }));
          const auto &validity = rebased->data()->buffers[0];
          int64_t copied = validity && !validity->parent() ? validity->size() : 0;
          return CacheEntry<arrow::Array>{rebased, copied};
        });

  return resident->columns.lookupOrMake(
      keyOf(data), [&]() -> arrow::Result<CacheEntry<arrow::Array>> {
        // Concatenating the one array is how Arrow is asked for a copy
        // that owns its buffers and so begins at their front. Room for
        // it comes out of the copies already held if it has to.
        ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> copied,
                              makingRoom([&] { return arrow::Concatenate({array}); }));
        return CacheEntry<arrow::Array>{copied, bytesOf(*copied->data())};
      });
}

/// `rows` with every column of it laid out from row zero, which is the
/// batch itself where nothing had to move.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
atRowZero(const std::shared_ptr<arrow::RecordBatch> &rows) {
  arrow::ArrayVector columns;
  bool moved = false;
  for (const auto &column : rows->columns()) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> read, atRowZero(column));
    moved |= read != column;
    columns.push_back(std::move(read));
  }
  if (!moved)
    return rows;
  return arrow::RecordBatch::Make(rows->schema(), rows->num_rows(), std::move(columns));
}

void reportLine(llvm::raw_ostream &stream, StringRef memory, const CacheStatistics &statistics) {
  stream << "fragment columns " << memory << ": " << statistics.hits << " hits, "
         << statistics.misses << " misses, " << statistics.evictions << " dropped, "
         << statistics.bytes << " of " << statistics.budget << " bytes held\n";
}

} // namespace

arrow::Result<std::vector<Fragment>> HostFragmentCache::fragmentsOf(const arrow::Table &table,
                                                                    StringRef origin, int64_t cap) {
  std::vector<Fragment> fragments;
  arrow::TableBatchReader reader(table);
  if (cap > 0)
    reader.set_chunksize(cap);
  while (true) {
    std::shared_ptr<arrow::RecordBatch> rows;
    ARROW_RETURN_NOT_OK(reader.ReadNext(&rows));
    if (!rows)
      break;
    ARROW_ASSIGN_OR_RAISE(rows, atRowZero(rows));
    fragments.push_back(Fragment{std::move(rows), origin});
  }
  return fragments;
}

void HostFragmentCache::setBudget(int64_t bytes) { resident->columns.setBudget(bytes); }

CacheStatistics HostFragmentCache::statistics() { return resident->columns.statistics(); }

bool HostFragmentCache::dropOldest() { return resident->columns.dropOldest(); }

void HostFragmentCache::clear() { resident->columns.clear(); }

std::string mlir::meld::fragmentCacheReport() {
  std::string report;
  llvm::raw_string_ostream stream(report);
  reportLine(stream, "in host memory", HostFragmentCache::statistics());
#if MELD_ENABLE_CUDA
  // Only when a card has been asked for a column, so that what a CPU run
  // reports does not depend on whether the build can reach a GPU.
  CacheStatistics onCards = DeviceFragmentCache::statistics();
  if (onCards.hits != 0 || onCards.misses != 0)
    reportLine(stream, "on the GPU", onCards);
#endif
  return report;
}
