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

/// Which bucket a row's keys belong in, its NULLs hashed as zero, as the
/// build hashes them. The count of buckets is a power of two, so it is
/// the low bits of the hash.
MELD_RT int64_t bucketOf(const MeldJoinTable &table, const uint64_t *keys, uint64_t keyNulls) {
  uint64_t hash = 0;
  for (int32_t key = 0; key < table.keyCount; ++key)
    hash = meldHashKeyInto(hash, keyNulls >> key & 1 ? 0 : keys[key]);
  return static_cast<int64_t>(hash & static_cast<uint64_t>(table.buckets - 1));
}

} // namespace

namespace mlir::meld {

int64_t joinTableBuckets(int64_t rows) {
  return static_cast<int64_t>(std::bit_ceil(static_cast<uint64_t>(rows > 0 ? rows : 1)));
}

JoinTableLayout buildJoinTable(int64_t *offsets, int64_t *rowIds, int64_t buckets, int32_t keyCount,
                               uint64_t nullSafeKeys, const MeldJoinFragment *fragments,
                               int64_t fragmentCount) {
  for (int64_t bucket = 0; bucket <= buckets; ++bucket)
    offsets[bucket] = 0;

  // Counted first, because where a bucket's run starts is where every run
  // before it ends, and nothing knows that until every row has been
  // placed. Two passes over the keys rather than one pass and a list per
  // bucket: a list per bucket is an allocation per bucket and a pointer
  // chased per candidate, and this is neither.
  JoinTableLayout layout;
  for (int64_t index = 0; index < fragmentCount; ++index) {
    const MeldJoinFragment &fragment = fragments[index];
    for (int64_t row = 0; row < fragment.rows; ++row) {
      int64_t bucket = meldJoinBucketOfRow(fragment, row, keyCount, nullSafeKeys, buckets);
      if (bucket < 0)
        continue;
      ++offsets[bucket];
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
      int64_t bucket = meldJoinBucketOfRow(fragment, row, keyCount, nullSafeKeys, buckets);
      if (bucket >= 0)
        rowIds[offsets[bucket]++] = meldJoinRowId(index, row);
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
  // Nothing in the table has a NULL key but of the null-safe ones, so a
  // probe that has another is looking for rows that are not there, and
  // looking costs a hash and a load it need not pay.
  if ((keyNulls & ~table->nullSafeKeys) != 0) {
    *count = 0;
    return table->rowIds;
  }

  int64_t bucket = bucketOf(*table, keyWords, keyNulls);
  int64_t first = table->bucketOffsets[bucket];
  *count = table->bucketOffsets[bucket + 1] - first;
  return table->rowIds + first;
}

MELD_RT int32_t meld_join_met_null(const MeldJoinTable *table, uint64_t keyNulls) {
  return keyNulls != 0 ? table->buildRows > 0 : table->nullKeyRows > 0;
}
