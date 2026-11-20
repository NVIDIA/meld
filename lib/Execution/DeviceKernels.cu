//===- DeviceKernels.cu - What follows a launch, on the card ----*- CUDA -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Kernels of Meld's own, for work on the card that does not depend on a
// plan. They are compiled once, by nvcc, and loaded beside the plan's own
// module. `DeviceKernels.cpp` launches them.
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/DeviceFunctions.h"
#include "meld/Runtime/JoinTable.h"

#include <cstdint>

namespace {

__device__ int64_t globalIndex() {
  return static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ int64_t globalStride() { return static_cast<int64_t>(gridDim.x) * blockDim.x; }

/// The rows below `end` that the kernel's grid gives the calling thread.
__device__ MeldThreadRows gridRows(int64_t end) { return {globalIndex(), globalStride(), end}; }

/// The rounds of a block's lanes a tile of a group table's slots, or of a
/// join table's buckets, is, which `DeviceKernels.cpp` sizes the grid by.
constexpr int64_t claimRounds = 16;

/// The tile that the kernel's grid gives the calling thread's block, and the
/// thread's place in the block. `DeviceKernels.cpp` launches one block per
/// tile.
__device__ MeldTileThread gridTile() { return {blockIdx.x, threadIdx.x, blockDim.x, claimRounds}; }

} // namespace

extern "C" {

/// `rows` bits from bit `fromBit` of `from`, set at bit `toBit` on of `to`.
__global__ void meld_copy_bits(const uint8_t *from, int64_t fromBit, int64_t rows, uint32_t *to,
                               int64_t toBit) {
  meldCopyBits(from, fromBit, to, toBit, gridRows(rows));
}

// A group table is compacted in three steps: each block counts the taken
// slots of its tile, the host adds the counts up into where each tile's
// groups start, and each block then works out the row of every taken slot
// in its tile. The tile is a block's worth of slots `claimRounds` times
// over, so that the counts the host reads are few. Blocks are 256 lanes.

/// How many of tile `blockIdx.x`'s slots a group took, into `counts`.
__global__ void meld_count_claims(const uint16_t *claims, int64_t slots, int64_t *counts) {
  meldCountClaims<MeldBlockBarrier>(claims, slots, counts, gridTile());
}

/// The row each slot's group goes to, in slot order from `starts[tile]`,
/// or -1 for a slot no group took.
__global__ void meld_place_claims(const uint16_t *claims, int64_t slots, const int64_t *starts,
                                  int64_t *rows) {
  __shared__ int64_t next;
  __shared__ int32_t perWarp[8];
  meldPlaceClaims<MeldBlockBarrier>(claims, slots, starts, rows, gridTile(), &next, perWarp);
}

/// Each taken slot's value of `bytes` bytes, moved to its row.
__global__ void meld_gather_values(const uint8_t *from, const int64_t *rows, int64_t slots,
                                   uint8_t *to, int32_t bytes) {
  meldGatherValues(from, rows, to, bytes, gridRows(slots));
}

/// The length of each of the first `rows` string keys, or zero for a NULL
/// key, into `lengths`.
__global__ void meld_string_key_lengths(const MeldStringKey *keys, const uint8_t *validity,
                                        int64_t rows, int32_t *lengths) {
  meldStringKeyLengths(keys, validity, lengths, gridRows(rows));
}

/// The bytes of each of the first `rows` string keys, copied to where
/// `offsets` puts them in `chars`.
__global__ void meld_copy_string_keys(const MeldStringKey *keys, const int32_t *offsets,
                                      int64_t rows, uint8_t *chars) {
  meldCopyStringKeys(keys, offsets, chars, gridRows(rows));
}

/// Each taken slot's bit, set at its row of `to`, which arrives cleared.
__global__ void meld_gather_bits(const uint8_t *from, const int64_t *rows, int64_t slots,
                                 uint32_t *to) {
  meldGatherBits(from, rows, to, gridRows(slots));
}

// A join's table, built as `buildJoinTable` builds one: count, scan, scatter.
// Order within a bucket is whatever the atomics give; a probe checks them all.

/// Every row of `fragment` that can pair, counted into its bucket.
__global__ void meld_count_join_rows(MeldJoinFragment fragment, int32_t keyCount,
                                     uint64_t nullSafeKeys, int64_t buckets,
                                     unsigned long long *counts) {
  meldCountJoinRows(fragment, keyCount, nullSafeKeys, buckets, counts, gridRows(fragment.rows));
}

/// Of tile `blockIdx.x`'s buckets: the rows they hold, the most any one of
/// them holds and how many hold anything, three words a tile in `sums`.
__global__ void meld_sum_join_buckets(const int64_t *counts, int64_t buckets, int64_t *sums) {
  __shared__ MeldSumJoinBucketsScratch scratch;
  meldSumJoinBuckets<MeldBlockBarrier>(counts, buckets, sums, gridTile(), &scratch);
}

/// Where each bucket's ids start, from `starts[tile]` for tile
/// `blockIdx.x`, into `offsets` and over `counts`, which the rows then
/// walk along as they take their places. The last bucket also writes
/// where it ends.
__global__ void meld_place_join_buckets(int64_t *counts, int64_t buckets, const int64_t *starts,
                                        int64_t *offsets) {
  __shared__ int64_t perWarp[32];
  meldPlaceJoinBuckets<MeldBlockBarrier>(counts, buckets, starts, offsets, gridTile(), perWarp);
}

/// Every row of `fragment`, the `index`th, that can pair, its id put in
/// the next place in its bucket.
__global__ void meld_scatter_join_rows(MeldJoinFragment fragment, int64_t index, int32_t keyCount,
                                       uint64_t nullSafeKeys, int64_t buckets,
                                       unsigned long long *next, int64_t *rowIds) {
  meldScatterJoinRows(fragment, index, keyCount, nullSafeKeys, buckets, next, rowIds,
                      gridRows(fragment.rows));
}

} // extern "C"
