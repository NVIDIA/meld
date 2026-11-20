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

/// What the block's lanes before this one were given, added up, and what
/// all of them were given in `total`. Every lane of the block has to call.
__device__ int64_t blockExclusiveSum(int64_t value, int64_t &total) {
  __shared__ int64_t perWarp[32];
  unsigned lane = threadIdx.x & 31;
  unsigned warp = threadIdx.x >> 5;

  int64_t inclusive = value;
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    int64_t below = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset)
      inclusive += below;
  }
  if (lane == 31)
    perWarp[warp] = inclusive;
  __syncthreads();

  int64_t before = 0;
  total = 0;
  for (unsigned each = 0; each < blockDim.x / 32; ++each) {
    if (each < warp)
      before += perWarp[each];
    total += perWarp[each];
  }
  __syncthreads();
  return before + inclusive - value;
}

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
  int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x * claimRounds;
  int64_t taken = 0;
  for (int64_t round = 0; round < claimRounds; ++round) {
    int64_t slot = first + round * blockDim.x + threadIdx.x;
    taken += __syncthreads_count(slot < slots && claims[slot] != 0);
  }
  if (threadIdx.x == 0)
    counts[blockIdx.x] = taken;
}

/// The row each slot's group goes to, in slot order from `starts[tile]`,
/// or -1 for a slot no group took.
__global__ void meld_place_claims(const uint16_t *claims, int64_t slots, const int64_t *starts,
                                  int64_t *rows) {
  __shared__ int64_t next;
  __shared__ int32_t perWarp[8];
  if (threadIdx.x == 0)
    next = starts[blockIdx.x];

  unsigned lane = threadIdx.x & 31;
  unsigned warp = threadIdx.x >> 5;
  int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x * claimRounds;
  for (int64_t round = 0; round < claimRounds; ++round) {
    int64_t slot = first + round * blockDim.x + threadIdx.x;
    bool taken = slot < slots && claims[slot] != 0;
    unsigned ballot = __ballot_sync(0xffffffffu, taken);
    if (lane == 0)
      perWarp[warp] = __popc(ballot);
    __syncthreads();

    int64_t row = next + __popc(ballot & ((1u << lane) - 1));
    for (unsigned before = 0; before < warp; ++before)
      row += perWarp[before];
    if (slot < slots)
      rows[slot] = taken ? row : -1;
    __syncthreads();

    if (threadIdx.x == 0)
      for (unsigned each = 0; each < blockDim.x / 32; ++each)
        next += perWarp[each];
    __syncthreads();
  }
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
  __shared__ unsigned long long held;
  __shared__ long long most;
  __shared__ unsigned long long filled;
  if (threadIdx.x == 0) {
    held = 0;
    most = 0;
    filled = 0;
  }
  __syncthreads();

  int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x * claimRounds;
  unsigned long long lanesHeld = 0;
  long long lanesMost = 0;
  unsigned long long lanesFilled = 0;
  for (int64_t round = 0; round < claimRounds; ++round) {
    int64_t bucket = first + round * blockDim.x + threadIdx.x;
    int64_t count = bucket < buckets ? counts[bucket] : 0;
    lanesHeld += count;
    lanesMost = count > lanesMost ? count : lanesMost;
    lanesFilled += count > 0;
  }
  atomicAdd(&held, lanesHeld);
  atomicMax(&most, lanesMost);
  atomicAdd(&filled, lanesFilled);
  __syncthreads();

  if (threadIdx.x == 0) {
    sums[3 * blockIdx.x] = static_cast<int64_t>(held);
    sums[3 * blockIdx.x + 1] = most;
    sums[3 * blockIdx.x + 2] = static_cast<int64_t>(filled);
  }
}

/// Where each bucket's ids start, from `starts[tile]` for tile
/// `blockIdx.x`, into `offsets` and over `counts`, which the rows then
/// walk along as they take their places. The last bucket also writes
/// where it ends.
__global__ void meld_place_join_buckets(int64_t *counts, int64_t buckets, const int64_t *starts,
                                        int64_t *offsets) {
  int64_t next = starts[blockIdx.x];
  int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x * claimRounds;
  for (int64_t round = 0; round < claimRounds; ++round) {
    int64_t bucket = first + round * blockDim.x + threadIdx.x;
    int64_t count = bucket < buckets ? counts[bucket] : 0;
    int64_t total = 0;
    int64_t start = next + blockExclusiveSum(count, total);
    if (bucket < buckets) {
      offsets[bucket] = start;
      counts[bucket] = start;
      if (bucket == buckets - 1)
        offsets[buckets] = start + count;
    }
    next += total;
  }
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
