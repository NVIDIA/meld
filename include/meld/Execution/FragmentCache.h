//===- FragmentCache.h - Fragment columns kept in memory --------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Where a table becomes the fragments a unit is run over, and where what
// that costs is kept.
//
// A unit reads a column from row zero — the ABI says so, so that no
// generated load pays for an offset — and a fragmented table does not
// give one: every fragment but the first of a chunk starts partway into
// it, and a bitmap cannot even be pointed at partway through. Those
// fragments of a plain column in this machine's memory are copied, and the
// copy is kept here for the next query over the same rows.
//
// Nothing else is copied and nothing else is held: a fragment that does
// start at row zero is the chunk's own buffer, handed straight on. So is a
// fragment of an encoded column, whose channels are read from the chunk
// it starts, and of a column on the GPU, which starts partway into its
// buffers unless a bitmap has to be shifted there.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_FRAGMENTCACHE_H
#define MELD_EXECUTION_FRAGMENTCACHE_H

#include "meld/Execution/BoundTable.h"
#include "meld/Execution/DeviceMemory.h"
#include "meld/Execution/LruCache.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mlir::meld {

/// One column of a fragment as a unit reads it, from the fragment's first
/// row.
struct FragmentColumn {
  /// Absent for an encoded column.
  DataBuffer values;
  /// Absent when no row is NULL.
  DataBuffer validity;
  /// An encoded column's channels, rebased to the fragment's first chunk,
  /// or a string column's bytes, which its offsets reach from the start,
  /// and its 64-bit offsets, absent where they are 32-bit ones in `values`.
  std::vector<DataBuffer> channels;
};

/// A run of an input table's rows, and where it came from.
///
/// A table is rarely one run: it may be backed by a file apiece, or
/// fragmented to be read. The origin says which of those a fragment
/// belongs to, and it is what decides where the fragment runs: fragments
/// of one origin are read by one card. It is an opaque label, so what
/// derives it is no concern of a run's.
struct Fragment {
  int64_t rows = 0;
  std::vector<FragmentColumn> columns;
  StringRef origin;
};

/// The fragment columns this machine's memory is holding.
///
/// One cache serves every query in the process, as the caches of compiled
/// code do, because the point of it is the second query: a run of a plan
/// that reads rows another run has already laid out finds them laid out.
class HostFragmentCache {
public:
  /// The fragments of `table`, each of at most `cap` rows, or as the
  /// table has them when `cap` is zero, all of them from `origin`.
  ///
  /// Every column of every fragment starts at row zero, which is what a
  /// unit is promised. A column already starting there is the table's
  /// own; one that does not is a copy, taken from the cache when the
  /// cache has it and put there when it does not. A fragment of an encoded
  /// column has to start a chunk of its scheme.
  ///
  /// A bitmap on a card that does not start a byte is shifted there, into
  /// memory from `deviceMemory`, or from Meld's own where that is null.
  static arrow::Result<std::vector<Fragment>> fragmentsOf(const BoundTable &table, StringRef origin,
                                                          int64_t cap,
                                                          DeviceAllocator *deviceMemory = nullptr);

  /// Holds at most `bytes` of copies from here on. The default is half
  /// of what the machine has: a copy kept here keeps the rows it was made
  /// from alive beside it, so the cache is never the only claim on
  /// memory that its own size suggests.
  static void setBudget(int64_t bytes);

  static CacheStatistics statistics();

  /// Lets go of the copy kept longest without being asked for that no
  /// query is still reading, and says whether there was one. For a
  /// reservation that has found no room; `makingRoom` below is how it is
  /// usually reached.
  static bool dropOldest();

  /// Lets go of every copy held. What a query is reading lives until the
  /// query is done with it.
  static void clear();
};

/// Runs `reserve`, and for as long as it answers that this machine is
/// out of memory, lets go of a fragment column held here and runs it
/// again — failing once there is none left that giving up would free.
///
/// The budget is a ceiling on what is kept rather than a promise of what
/// is left: whatever is reserving comes first, and the copy it takes the
/// room from can be made again. A card does the same with its columns,
/// from inside its own allocator.
///
/// What a query in flight is reading is not room and is not taken, so
/// what this can take is what earlier queries left behind; see
/// `LruCache::dropOldest`. Reserving does not hold the cache's lock,
/// which is what lets it ask the cache for room at all.
template <typename Reserve> auto makingRoom(Reserve reserve) -> decltype(reserve()) {
  while (true) {
    decltype(reserve()) reserved = reserve();
    if (reserved.ok() || !reserved.status().IsOutOfMemory() || !HostFragmentCache::dropOldest())
      return reserved;
  }
}

/// What the fragment caches have been asked for and are holding, a line
/// for each memory that has been asked anything. For a driver with a flag
/// for it, and for a test of what a second query finds.
std::string fragmentCacheReport();

} // namespace mlir::meld

#endif // MELD_EXECUTION_FRAGMENTCACHE_H
