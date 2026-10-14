//===- JoinTable.cpp - Pairing rows by key, as the runtime does it --------===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/JoinTable.h"

#include "meld/Runtime/Hash.h"

#include <bit>

namespace {

/// Whether `fragment`'s row can pair at all, and what its keys come to
/// when it can. A row with a NULL among its keys cannot: equality answers
/// false beside a NULL, so there is nothing on the other side it would
/// ever be paired with.
bool keysOf(const MeldJoinFragment &fragment, int64_t row, int32_t keyCount, uint64_t *keys) {
  for (int32_t key = 0; key < keyCount; ++key) {
    const MeldColumn &column = fragment.keys[key];
    if (!meldIsValid(column, row))
      return false;
    keys[key] = meldWordAt(column, row);
  }
  return true;
}

/// Which bucket a row's keys belong in. The count of buckets is a power
/// of two, so it is the low bits of the hash.
MELD_RT int64_t bucketOf(const MeldJoinTable &table, const uint64_t *keys) {
  uint64_t hash = meldHashKeys(keys, table.keyCount);
  return static_cast<int64_t>(hash & static_cast<uint64_t>(table.buckets - 1));
}

} // namespace

namespace mlir::meld {

int64_t joinTableBuckets(int64_t rows) {
  return static_cast<int64_t>(std::bit_ceil(static_cast<uint64_t>(rows > 0 ? rows : 1)));
}

JoinTableLayout buildJoinTable(int64_t *offsets, int64_t *rowIds, int64_t buckets, int32_t keyCount,
                               const MeldJoinFragment *fragments, int64_t fragmentCount) {
  // Described before it is filled in, so that the two passes below bucket
  // a row the way `meld_join_rows` will go looking for it.
  MeldJoinTable table{offsets, rowIds, buckets, keyCount};

  for (int64_t bucket = 0; bucket <= buckets; ++bucket)
    offsets[bucket] = 0;

  // Counted first, because where a bucket's run starts is where every run
  // before it ends, and nothing knows that until every row has been
  // placed. Two passes over the keys rather than one pass and a list per
  // bucket: a list per bucket is an allocation per bucket and a pointer
  // chased per candidate, and this is neither.
  uint64_t keys[meldMaxJoinKeys];
  JoinTableLayout layout;
  for (int64_t index = 0; index < fragmentCount; ++index) {
    const MeldJoinFragment &fragment = fragments[index];
    for (int64_t row = 0; row < fragment.rows; ++row) {
      if (!keysOf(fragment, row, keyCount, keys))
        continue;
      ++offsets[bucketOf(table, keys)];
      ++layout.rows;
    }
  }

  // The counts become where each run starts, and the scatter below then
  // walks each of them along as it fills it. So by the end `offsets[b]`
  // holds where bucket `b` *ends*, which is where bucket `b + 1` begins —
  // one shift up puts every run back at its start, and costs nothing
  // beside a cursor array that would have to be allocated and thrown
  // away.
  int64_t running = 0;
  for (int64_t bucket = 0; bucket < buckets; ++bucket) {
    int64_t count = offsets[bucket];
    offsets[bucket] = running;
    running += count;
  }

  for (int64_t index = 0; index < fragmentCount; ++index) {
    const MeldJoinFragment &fragment = fragments[index];
    for (int64_t row = 0; row < fragment.rows; ++row) {
      if (!keysOf(fragment, row, keyCount, keys))
        continue;
      rowIds[offsets[bucketOf(table, keys)]++] = meldJoinRowId(index, row);
    }
  }

  for (int64_t bucket = buckets; bucket > 0; --bucket)
    offsets[bucket] = offsets[bucket - 1];
  offsets[0] = 0;

  for (int64_t bucket = 0; bucket < buckets; ++bucket) {
    int64_t held = offsets[bucket + 1] - offsets[bucket];
    if (held > layout.mostInABucket)
      layout.mostInABucket = held;
    if (held > 0)
      ++layout.filledBuckets;
  }
  return layout;
}

} // namespace mlir::meld

//===----------------------------------------------------------------------===//
// What the generated code calls
//===----------------------------------------------------------------------===//

MELD_RT const int64_t *meld_join_rows(const MeldJoinTable *table, const uint64_t *keyWords,
                                      uint64_t keyNulls, int64_t *count) {
  // Nothing in the table has a NULL key, so a probe that has one is
  // looking for rows that are not there, and looking costs a hash and a
  // load it need not pay.
  if (keyNulls != 0) {
    *count = 0;
    return table->rowIds;
  }

  int64_t bucket = bucketOf(*table, keyWords);
  int64_t first = table->bucketOffsets[bucket];
  *count = table->bucketOffsets[bucket + 1] - first;
  return table->rowIds + first;
}
