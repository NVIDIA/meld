//===- JoinTable.h - Pairing rows by key, as the runtime does it -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Used by generated code to find the rows one side of a join pairs with.
//
// The table is CSR and nothing more: every row of the build side as one
// array of row ids, sorted into buckets by the hash of its keys, with a
// second array saying where each bucket's run of ids starts.
//
// Nothing is probed and nothing is claimed. The table is built once, by
// one thread, before any unit reads it, and is read-only from then on, so
// two keys that collide share a bucket.
//
// It costs the table its precision, and that is by design. The filter is
// still evaluated, since the match could be a false positive.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_JOINTABLE_H
#define MELD_RUNTIME_JOINTABLE_H

#include "meld/Runtime/Column.h"
#include "meld/Runtime/Hash.h"

#include <cstdint>

/// How many columns one join may pair on. A probe's NULL flags are handed
/// over as a word of bits, and this is how many fit.
inline constexpr int32_t meldMaxJoinKeys = 64;

/// Where the fragment sits in a row id, the row taking the bits below it.
///
/// A row of the build side is named by two numbers — which fragment of
/// the input it is in, and which row of that fragment — and they are
/// packed into one word because the probe's innermost loop reads one per
/// candidate: two arrays would be two loads where this is one and a
/// shift.
///
/// The fragment is counted from the build input's first and not from the
/// unit's, so that a table says nothing about how many fragments the
/// inputs before it were given. That is what lets one table serve every
/// call of a unit, whatever share of the driving table each was given.
inline constexpr int32_t meldJoinFragmentShift = 32;

/// The rows one fragment of a build side may hold, which is what the
/// packing above leaves room for.
inline constexpr int64_t meldMaxJoinFragmentRows = int64_t{1} << meldJoinFragmentShift;

/// Where the row sits in a row id, the fragment being what is left above
/// it. Generated code takes an id apart with this and the shift, so both
/// are here rather than written into the lowering.
inline constexpr int64_t meldJoinRowMask = meldMaxJoinFragmentRows - 1;

MELD_RT inline int64_t meldJoinRowId(int64_t fragment, int64_t row) {
  return (fragment << meldJoinFragmentShift) | row;
}

/// The table a probe reads, as whoever built it describes it. A unit is
/// handed this and passes it back unread.
struct MeldJoinTable {
  /// Where each bucket's run of ids starts in `rowIds`, and where the
  /// last of them ends: `buckets + 1` words, never falling.
  const int64_t *bucketOffsets;

  /// Every row of the build side that can pair at all, bucket by bucket,
  /// each a row id as packed above.
  const int64_t *rowIds;

  /// How many buckets there are, always a power of two, so that the
  /// bucket a hash lands in is its low bits and no division is needed.
  int64_t buckets;

  /// How many columns a row is bucketed by.
  int32_t keyCount;

  /// Which of them pair a NULL with a NULL, one bit each, low bit first:
  /// the keys of `is_not_distinct_from` rather than of `equal`.
  uint64_t nullSafeKeys;

  /// Whether the build side holds any row, and any the table leaves out
  /// for a NULL among its keys. A probe that matched nothing may still
  /// have compared NULL with one of them, which a mark join answers. A
  /// table over one part of a build side holds these of the whole.
  bool holdsRows;
  bool holdsNullKeyRows;
};

/// One fragment of a build side, as the build reads it.
struct MeldJoinFragment {
  /// The columns the rows are paired by, in the order a probe hands its
  /// keys over. Not every column of the fragment — the rest are read by
  /// the unit, which has the types for it, and never here.
  const MeldColumn *keys;

  /// How far they run, nothing about the buffers themselves saying so.
  int64_t rows;
};

/// The bucket of `fragment`'s `row` among `buckets`, by the hash
/// `meld_join_rows` looks a probe's keys up by, or -1 for a row with a
/// NULL among its keys other than `nullSafeKeys`: equality answers false
/// beside a NULL, so there is nothing on the other side such a row would
/// ever be paired with. A NULL of a null-safe key is hashed as zero.
MELD_RT inline int64_t meldJoinBucketOfRow(const MeldJoinFragment &fragment, int64_t row,
                                           int32_t keyCount, uint64_t nullSafeKeys,
                                           int64_t buckets) {
  uint64_t hash = 0;
  for (int32_t key = 0; key < keyCount; ++key) {
    const MeldColumn &column = fragment.keys[key];
    uint64_t word = 0;
    if (meldIsValid(column, row))
      word = meldWordAt(column, row);
    else if (!(nullSafeKeys >> key & 1))
      return -1;
    hash = meldHashKeyInto(hash, word);
  }
  return static_cast<int64_t>(hash & static_cast<uint64_t>(buckets - 1));
}

extern "C" {

/// The rows of the build side that may pair with the keys in `keyWords`:
/// where their ids start, with how many of them there are written through
/// `count`.
///
/// They are candidates and not matches, for the reason at the top of this
/// file, and what weeds them out is the filter the caller runs over each
/// pair anyway.
///
/// A key arrives as the low bits of its value and nothing else, exactly
/// as a group's key does, and `keyNulls` says which of them are NULL, one
/// bit each, low bit first. A probe with a NULL among its keys pairs with
/// nothing and is told so here: equality answers false beside a NULL
/// whatever stands on the other side, so there is no row it could reach.
/// A NULL among the table's null-safe keys is looked up as the build
/// hashed it, whatever its word holds.
MELD_RT const int64_t *meld_join_rows(const MeldJoinTable *table, const uint64_t *keyWords,
                                      uint64_t keyNulls, int64_t *count);

/// Whether a probe of a table over one key compared NULL with some row of
/// the build side, given whether its own key is NULL: a NULL key compares
/// NULL with every row, any other with the rows whose key is NULL. Nonzero
/// where it did.
MELD_RT int32_t meld_join_met_null(const MeldJoinTable *table, uint64_t keyNulls);

} // extern "C"

namespace mlir::meld {

/// What a mark join answers by of a whole build side, for a table built
/// over one part of it: whether it holds any row, and any with a NULL
/// among the keys the join pairs by, other than its null-safe ones.
struct WholeBuildSide {
  bool holdsRows = false;
  bool holdsNullKeyRows = false;
};

/// The buckets a table over `rows` rows is given: as many as there are
/// rows, rounded up to a power of two and never nothing, so that a bucket
/// holds about one row and a collision is the exception rather than the
/// thing the lookup is built around.
int64_t joinTableBuckets(int64_t rows);

/// What building a table left behind, which is not something the rows
/// going into it can say in advance.
struct JoinTableLayout {
  /// How many rows went in, which is how many ids `rowIds` holds. Not
  /// always every row there was: one with a NULL among its keys pairs
  /// with nothing, so it is left out rather than carried and rejected at
  /// every probe that meets it.
  int64_t rows = 0;

  /// The most ids any one bucket holds, which is the most candidates a
  /// probe can come back with.
  ///
  /// It is what a join's answer can be no larger than. A pairing writes
  /// at most this many rows per probing row — rather than the whole of
  /// the build side per probing row, which is what a cross join costs and
  /// what sizing an equi join as one would charge it for.
  ///
  /// Only ever reached by a launch whose every probing row carries the
  /// one hottest key, so it is the ceiling to grow the answer towards and
  /// not the room to start it at. `rows / filledBuckets` is that.
  int64_t mostInABucket = 0;

  /// How many buckets hold anything.
  ///
  /// At the bucket counts `joinTableBuckets` gives, two keys rarely share
  /// a bucket, so this is as good as the distinct keys there were — and
  /// `rows` over it is what a probing row that matches at all meets on
  /// average, which is what the room for an answer is guessed from.
  int64_t filledBuckets = 0;
};

/// Sorts the rows of `fragments` into `buckets` buckets by their keys,
/// writing where each bucket's run starts into `offsets`, which is
/// `buckets + 1` words, and the ids themselves into `rowIds`, which needs
/// room for every row of every fragment.
///
/// One thread, once, before any unit reads a word of it.
JoinTableLayout buildJoinTable(int64_t *offsets, int64_t *rowIds, int64_t buckets, int32_t keyCount,
                               uint64_t nullSafeKeys, const MeldJoinFragment *fragments,
                               int64_t fragmentCount);

} // namespace mlir::meld

#endif // MELD_RUNTIME_JOINTABLE_H
