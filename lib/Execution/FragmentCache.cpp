//===- FragmentCache.cpp - Fragment columns kept in memory ------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/FragmentCache.h"

#include "DeviceKernels.h"

#include "meld/Config.h"
#include "meld/Execution/CudaDevice.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>
#include <arrow/util/bitmap_ops.h>

#include <algorithm>
#include <cstring>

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
  llvm::SmallVector<std::shared_ptr<const void>, 2> owners;
  llvm::SmallVector<const void *, 2> buffers;
  int64_t offset = 0;
  int64_t length = 0;
  arrow::Type::type valueType = arrow::Type::NA;

  bool operator==(const FragmentColumnKey &other) const {
    return buffers == other.buffers && owners == other.owners && offset == other.offset &&
           length == other.length && valueType == other.valueType;
  }
};

struct HashFragmentColumn {
  size_t operator()(const FragmentColumnKey &key) const {
    llvm::hash_code hash = llvm::hash_combine(key.offset, key.length, key.valueType);
    for (const void *buffer : key.buffers)
      hash = llvm::hash_combine(hash, buffer);
    return static_cast<size_t>(hash);
  }
};

FragmentColumnKey keyOf(const ColumnChunk &chunk, arrow::Type::type type, int64_t offset,
                        int64_t length) {
  FragmentColumnKey key;
  for (const DataBuffer *buffer : {&chunk.values, &chunk.validity}) {
    key.owners.push_back(buffer->owner);
    key.buffers.push_back(buffer->data);
  }
  key.offset = offset;
  key.length = length;
  key.valueType = type;
  return key;
}

/// What this machine's memory holds, for every query in the process.
struct HostResidency {
  LruCache<FragmentColumnKey, FragmentColumn, HashFragmentColumn> columns;

  HostResidency() : columns(defaultBudget()) {}
};

llvm::ManagedStatic<HostResidency> resident;

int64_t bytesOf(const FragmentColumn &column) {
  return column.values.bytes + column.validity.bytes;
}

/// `column` with every buffer of it held by `entry`, so that the cache does
/// not let go of the entry while a fragment is reading it.
FragmentColumn heldBy(const std::shared_ptr<FragmentColumn> &entry) {
  FragmentColumn held = *entry;
  for (DataBuffer *buffer : {&held.values, &held.validity})
    if (buffer->present())
      buffer->owner = entry;
  return held;
}

arrow::Result<DataBuffer> copyOfBits(const DataBuffer &bits, int64_t offset, int64_t rows) {
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> copied, makingRoom([&] {
                          return arrow::internal::CopyBitmap(
                              arrow::default_memory_pool(), static_cast<const uint8_t *>(bits.data),
                              offset, rows);
                        }));
  return DataBuffer::host(std::move(copied));
}

/// `rows` bits of `bits` from bit `offset`, from a byte of their own: a
/// window on them where `offset` starts a byte, and a copy where it does
/// not, a card's on the card.
arrow::Result<DataBuffer> bitsFrom(const DataBuffer &bits, int64_t offset, int64_t rows,
                                   DeviceAllocator *deviceMemory) {
  if (!bits.present() || offset % 8 == 0)
    return bits.from(offset / 8);
  if (!bits.onDevice())
    return copyOfBits(bits, offset, rows);
#if MELD_ENABLE_CUDA
  DeviceWork work;
  if (deviceMemory)
    work.allocator = deviceMemory;
  return shiftBitsOnDevice(bits, offset, rows, work);
#else
  (void)deviceMemory;
  return arrow::Status::NotImplemented("no GPU to shift a bitmap on");
#endif
}

/// The rows `rows` from `row` of `chunk`'s plain column, from row zero:
/// the chunk's own buffers where they start there, and the copy the cache
/// holds of them where they do not.
arrow::Result<FragmentColumn> plainAt(const BoundColumn &column, const ColumnChunk &chunk,
                                      int64_t row, int64_t rows, DeviceAllocator *deviceMemory) {
  int64_t start = chunk.offset + row;
  if (start == 0)
    return FragmentColumn{chunk.values, chunk.validity, {}};

  const arrow::DataType &type = *column.field->type();
  int64_t bits = type.id() == arrow::Type::BOOL
                     ? 1
                     : static_cast<const arrow::FixedWidthType &>(type).bit_width();

  // A column on the GPU is read in place, which only a bitmap that does not
  // start at a byte of its own gets in the way of.
  if (chunk.values.onDevice()) {
    FragmentColumn sliced;
    ARROW_ASSIGN_OR_RAISE(
        sliced.values, bits == 1 ? bitsFrom(chunk.values, start, rows, deviceMemory)
                                 : arrow::Result<DataBuffer>(chunk.values.from(start * bits / 8)));
    ARROW_ASSIGN_OR_RAISE(sliced.validity, bitsFrom(chunk.validity, start, rows, deviceMemory));
    return sliced;
  }

  ARROW_ASSIGN_OR_RAISE(
      std::shared_ptr<FragmentColumn> entry,
      resident->columns.lookupOrMake(
          keyOf(chunk, type.id(), start, rows), [&]() -> arrow::Result<CacheEntry<FragmentColumn>> {
            auto copied = std::make_shared<FragmentColumn>();
            if (bits == 1) {
              ARROW_ASSIGN_OR_RAISE(copied->values, copyOfBits(chunk.values, start, rows));
            } else {
              int64_t bytes = rows * bits / 8;
              ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> values,
                                    makingRoom([&] { return arrow::AllocateBuffer(bytes); }));
              std::memcpy(values->mutable_data(),
                          static_cast<const uint8_t *>(chunk.values.data) + start * bits / 8,
                          bytes);
              copied->values = DataBuffer::host(std::move(values));
            }
            if (chunk.validity.present()) {
              ARROW_ASSIGN_OR_RAISE(copied->validity, copyOfBits(chunk.validity, start, rows));
            }
            return CacheEntry<FragmentColumn>{copied, bytesOf(*copied)};
          }));
  return heldBy(entry);
}

/// `rows` bits of `chunk`'s validity from bit `row`, from a byte of their
/// own: the cache's copy where a host bitmap does not start one there.
arrow::Result<DataBuffer> validityAt(const ColumnChunk &chunk, int64_t row, int64_t rows,
                                     DeviceAllocator *deviceMemory) {
  if (row % 8 == 0 || !chunk.validity.present() || chunk.validity.onDevice())
    return bitsFrom(chunk.validity, row, rows, deviceMemory);

  ARROW_ASSIGN_OR_RAISE(
      std::shared_ptr<FragmentColumn> entry,
      resident->columns.lookupOrMake(keyOf(chunk, arrow::Type::NA, row, rows),
                                     [&]() -> arrow::Result<CacheEntry<FragmentColumn>> {
                                       auto copied = std::make_shared<FragmentColumn>();
                                       ARROW_ASSIGN_OR_RAISE(copied->validity,
                                                             copyOfBits(chunk.validity, row, rows));
                                       return CacheEntry<FragmentColumn>{copied, bytesOf(*copied)};
                                     }));
  return heldBy(entry).validity;
}

/// The rows `rows` from `row` of `chunk`'s encoded column, which start a
/// chunk of its scheme: its channels from that chunk on, and its validity
/// from that row.
arrow::Result<FragmentColumn> encodedAt(const BoundColumn &column, const ColumnChunk &chunk,
                                        int64_t row, int64_t rows, DeviceAllocator *deviceMemory) {
  int64_t chunkRows = column.encoding->chunkRows;
  if (row % chunkRows != 0)
    return arrow::Status::Invalid("a fragment of an encoded column starts at row ", row,
                                  ", which does not start a chunk of ", chunkRows, " rows");

  FragmentColumn sliced;
  for (const EncodedChannel &channel : chunk.channels) {
    int64_t from = row / chunkRows * channel.bytesPerChunk + row * channel.bytesPerRow;
    if (from > channel.buffer.bytes)
      return arrow::Status::Invalid("an encoded column's channel ends before row ", row);
    sliced.channels.push_back(channel.buffer.from(from));
  }
  ARROW_ASSIGN_OR_RAISE(sliced.validity, validityAt(chunk, row, rows, deviceMemory));
  return sliced;
}

/// The rows `rows` from `row` of `chunk`'s string column: its offsets and
/// validity from that row, and all of its bytes, which the offsets reach
/// from the start. 32-bit offsets are its values, and 64-bit ones the
/// channel after its bytes, as `ExecutionUnitABI` has a unit read them.
arrow::Result<FragmentColumn> stringsAt(const ColumnChunk &chunk, int64_t row, int64_t rows,
                                        DeviceAllocator *deviceMemory) {
  int64_t start = chunk.offset + row;
  DataBuffer offsets = chunk.values.from(start * chunk.offsetBytes);
  FragmentColumn sliced;
  sliced.channels.push_back(chunk.channels.front().buffer);
  if (chunk.offsetBytes == sizeof(int32_t)) {
    sliced.values = std::move(offsets);
    sliced.channels.emplace_back();
  } else {
    sliced.channels.push_back(std::move(offsets));
  }
  ARROW_ASSIGN_OR_RAISE(sliced.validity, validityAt(chunk, start, rows, deviceMemory));
  return sliced;
}

void reportLine(llvm::raw_ostream &stream, StringRef memory, const CacheStatistics &statistics) {
  stream << "fragment columns " << memory << ": " << statistics.hits << " hits, "
         << statistics.misses << " misses, " << statistics.evictions << " dropped, "
         << statistics.bytes << " of " << statistics.budget << " bytes held\n";
}

} // namespace

arrow::Result<std::vector<Fragment>> HostFragmentCache::fragmentsOf(const BoundTable &table,
                                                                    StringRef origin, int64_t cap,
                                                                    DeviceAllocator *deviceMemory) {
  // A fragment lies within one chunk of every column, so it ends wherever
  // any column's chunk does, and after `cap` rows of one.
  std::vector<int64_t> ends{table.rows};
  for (const BoundColumn &column : table.columns) {
    int64_t end = 0;
    for (const ColumnChunk &chunk : column.chunks)
      ends.push_back(end += chunk.rows);
  }
  llvm::sort(ends);
  ends.erase(std::unique(ends.begin(), ends.end()), ends.end());

  // Where each column is: the chunk the next fragment starts in, and the
  // row that chunk starts at.
  std::vector<size_t> chunkOf(table.columns.size(), 0);
  std::vector<int64_t> chunkStart(table.columns.size(), 0);

  std::vector<Fragment> fragments;
  int64_t start = 0;
  for (int64_t end : ends) {
    for (; start < end; start = std::min(end, cap > 0 ? start + cap : end)) {
      int64_t rows = std::min(end, cap > 0 ? start + cap : end) - start;
      Fragment fragment;
      fragment.rows = rows;
      fragment.origin = origin;
      for (auto [index, column] : llvm::enumerate(table.columns)) {
        while (chunkStart[index] + column.chunks[chunkOf[index]].rows <= start) {
          chunkStart[index] += column.chunks[chunkOf[index]].rows;
          ++chunkOf[index];
        }
        const ColumnChunk &chunk = column.chunks[chunkOf[index]];
        int64_t row = start - chunkStart[index];
        ARROW_ASSIGN_OR_RAISE(FragmentColumn read,
                              column.encoded() ? encodedAt(column, chunk, row, rows, deviceMemory)
                              : column.field->type()->id() == arrow::Type::STRING
                                  ? stringsAt(chunk, row, rows, deviceMemory)
                                  : plainAt(column, chunk, row, rows, deviceMemory));
        fragment.columns.push_back(std::move(read));
      }
      fragments.push_back(std::move(fragment));
    }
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
