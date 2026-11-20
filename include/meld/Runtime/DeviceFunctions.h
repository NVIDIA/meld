//===- DeviceFunctions.h - Meld's device work, as functions ------*- CUDA -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The work of the kernels in `DeviceKernels.cu`, written as functions.
//
// Each kernel in `DeviceKernels.cu` calls one of these functions and gives
// it what the kernel's grid assigns to the calling thread. A kernel that is
// not Meld's can include this header and call the same functions with
// values that it chooses itself. That is how the work runs inside a kernel
// that stays on the GPU, where Meld cannot launch a kernel of its own.
//
// The functions are of two kinds. The first kind handles one row or one
// slot per thread, and each thread works alone. A caller says which rows a
// thread handles with a `MeldThreadRows`. The second kind handles a tile of
// slots with a group of threads that work together. A caller says which
// tile and which thread with a `MeldTileThread`, and also provides the
// barrier the group waits at and the memory the group shares.
//
// A function keeps nothing between calls. Every row and every tile has to
// be passed exactly once: several of the functions add to counters, and a
// row passed twice is counted twice.
//
// Only a CUDA compiler can read this header.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_DEVICEFUNCTIONS_H
#define MELD_RUNTIME_DEVICEFUNCTIONS_H

#include "meld/Runtime/JoinTable.h"

#include <cstdint>

/// The rows that one GPU thread processes in one call: `first`,
/// `first + stride`, `first + 2 * stride` and so on, stopping before `end`.
///
/// When `lanes` threads share the rows from `begin` to `end`, the thread
/// with index `lane` among them passes `{begin + lane, lanes, end}`.
struct MeldThreadRows {
  int64_t first;
  int64_t stride;
  int64_t end;
};

/// Sets one bit of a bitmap while other threads set other bits of it. The
/// bitmap has to be cleared beforehand and padded to a 32-bit word.
__device__ inline void meldSetBit(uint32_t *bits, int64_t index) {
  atomicOr(bits + (index >> 5), 1u << (index & 31));
}

/// Copies bit `fromBit + row` of `from` to bit `toBit + row` of `to` for
/// each row. `to` has to be cleared beforehand.
__device__ inline void meldCopyBits(const uint8_t *from, int64_t fromBit, uint32_t *to,
                                    int64_t toBit, MeldThreadRows rows) {
  for (int64_t row = rows.first; row < rows.end; row += rows.stride)
    if (meldBitAt(from, fromBit + row))
      meldSetBit(to, toBit + row);
}

/// Moves the value of each slot that a group took to the group's row.
/// `rowOfSlot` holds the row for each slot, or -1 for a slot that no group
/// took. A value is `bytes` bytes.
__device__ inline void meldGatherValues(const uint8_t *from, const int64_t *rowOfSlot, uint8_t *to,
                                        int32_t bytes, MeldThreadRows slots) {
  for (int64_t slot = slots.first; slot < slots.end; slot += slots.stride) {
    int64_t row = rowOfSlot[slot];
    if (row < 0)
      continue;
    switch (bytes) {
    case 1:
      to[row] = from[slot];
      break;
    case 2:
      reinterpret_cast<uint16_t *>(to)[row] = reinterpret_cast<const uint16_t *>(from)[slot];
      break;
    case 4:
      reinterpret_cast<uint32_t *>(to)[row] = reinterpret_cast<const uint32_t *>(from)[slot];
      break;
    case 8:
      reinterpret_cast<uint64_t *>(to)[row] = reinterpret_cast<const uint64_t *>(from)[slot];
      break;
    default:
      for (int32_t byte = 0; byte < bytes; ++byte)
        to[row * bytes + byte] = from[slot * bytes + byte];
    }
  }
}

/// Sets the bit of each slot that a group took at the group's row of `to`.
/// `to` has to be cleared beforehand.
__device__ inline void meldGatherBits(const uint8_t *from, const int64_t *rowOfSlot, uint32_t *to,
                                      MeldThreadRows slots) {
  for (int64_t slot = slots.first; slot < slots.end; slot += slots.stride) {
    int64_t row = rowOfSlot[slot];
    if (row >= 0 && meldBitAt(from, slot))
      meldSetBit(to, row);
  }
}

/// Writes the length of each row's string key to `lengths`. The length of
/// a NULL key is zero. `validity` is null when no key is NULL.
__device__ inline void meldStringKeyLengths(const MeldStringKey *keys, const uint8_t *validity,
                                            int32_t *lengths, MeldThreadRows rows) {
  for (int64_t row = rows.first; row < rows.end; row += rows.stride)
    lengths[row] = validity == nullptr || meldBitAt(validity, row) ? keys[row].length : 0;
}

/// Copies the bytes of each row's string key to `chars`. Row `row` writes
/// the bytes from `offsets[row]` up to `offsets[row + 1]`.
__device__ inline void meldCopyStringKeys(const MeldStringKey *keys, const int32_t *offsets,
                                          uint8_t *chars, MeldThreadRows rows) {
  for (int64_t row = rows.first; row < rows.end; row += rows.stride) {
    int32_t length = offsets[row + 1] - offsets[row];
    for (int32_t byte = 0; byte < length; ++byte)
      chars[offsets[row] + byte] = keys[row].bytes[byte];
  }
}

/// Adds one to the count of the bucket of each row of `fragment` that can
/// pair. `rows.end` is at most `fragment.rows`.
__device__ inline void meldCountJoinRows(const MeldJoinFragment &fragment, int32_t keyCount,
                                         uint64_t nullSafeKeys, int64_t buckets,
                                         unsigned long long *counts, MeldThreadRows rows) {
  for (int64_t row = rows.first; row < rows.end; row += rows.stride) {
    int64_t bucket = meldJoinBucketOfRow(fragment, row, keyCount, nullSafeKeys, buckets);
    if (bucket >= 0)
      atomicAdd(counts + bucket, 1ull);
  }
}

/// Writes the id of each row of `fragment` that can pair to the next free
/// place in the row's bucket. `fragment` is the `index`th fragment of the
/// build side. `next` holds the next free place of each bucket. `rows.end`
/// is at most `fragment.rows`.
__device__ inline void meldScatterJoinRows(const MeldJoinFragment &fragment, int64_t index,
                                           int32_t keyCount, uint64_t nullSafeKeys, int64_t buckets,
                                           unsigned long long *next, int64_t *rowIds,
                                           MeldThreadRows rows) {
  for (int64_t row = rows.first; row < rows.end; row += rows.stride) {
    int64_t bucket = meldJoinBucketOfRow(fragment, row, keyCount, nullSafeKeys, buckets);
    if (bucket >= 0)
      rowIds[atomicAdd(next + bucket, 1ull)] = meldJoinRowId(index, row);
  }
}

//===----------------------------------------------------------------------===//
// Tiles
//===----------------------------------------------------------------------===//

/// Which tile a thread works on, and which of the tile's threads it is.
///
/// `threads` threads work on tile `tile` together, and `index` is the
/// calling thread's index among them. The threads have to be whole warps,
/// with the threads of a warp numbered in the order of their lanes. The
/// threads go over the tile in `rounds` rounds, one slot per thread per
/// round, so a tile is `threads * rounds` slots of a group table, or that
/// many buckets of a join table.
///
/// The host reads one count per tile and adds the counts up, so the host
/// and every caller have to agree on how many slots a tile is.
struct MeldTileThread {
  int64_t tile;
  unsigned index;
  unsigned threads;
  int64_t rounds;
};

/// The barrier of a kernel whose whole block works on one tile.
///
/// A tile function takes its barrier as a template argument. `sync` returns
/// when every thread of the tile has called it. `count` does the same and
/// returns how many of those threads passed `true`. A kernel in which only
/// some of a block's threads work on the tile has to provide a barrier that
/// waits for those threads only.
struct MeldBlockBarrier {
  __device__ static void sync() { __syncthreads(); }
  __device__ static int count(bool flag) { return __syncthreads_count(flag); }
};

/// The memory that the threads of one tile share in `meldSumJoinBuckets`.
///
/// A tile function that shares memory between the tile's threads takes a
/// pointer to that memory. The caller provides separate memory for each
/// group of threads that works on a tile at the same time. The memory may be
/// shared memory or global memory. Nothing in it has to be set beforehand,
/// and nothing in it is needed after the call.
struct MeldSumJoinBucketsScratch {
  unsigned long long held;
  long long most;
  unsigned long long filled;
};

/// Writes to `counts[tile]` how many of the tile's slots a group took.
template <class Barrier>
__device__ inline void meldCountClaims(const uint16_t *claims, int64_t slots, int64_t *counts,
                                       MeldTileThread thread) {
  int64_t first = thread.tile * thread.threads * thread.rounds;
  int64_t taken = 0;
  for (int64_t round = 0; round < thread.rounds; ++round) {
    int64_t slot = first + round * thread.threads + thread.index;
    taken += Barrier::count(slot < slots && claims[slot] != 0);
  }
  if (thread.index == 0)
    counts[thread.tile] = taken;
}

/// Writes to `rows` the row that each of the tile's slots goes to, or -1
/// for a slot that no group took. Rows are given in slot order, starting
/// from `starts[tile]`. `next` points to one word and `perWarp` to one word
/// for each warp of the tile's threads, all of which the threads share.
template <class Barrier>
__device__ inline void meldPlaceClaims(const uint16_t *claims, int64_t slots, const int64_t *starts,
                                       int64_t *rows, MeldTileThread thread, int64_t *next,
                                       int32_t *perWarp) {
  if (thread.index == 0)
    *next = starts[thread.tile];

  unsigned lane = thread.index & 31;
  unsigned warp = thread.index >> 5;
  int64_t first = thread.tile * thread.threads * thread.rounds;
  for (int64_t round = 0; round < thread.rounds; ++round) {
    int64_t slot = first + round * thread.threads + thread.index;
    bool taken = slot < slots && claims[slot] != 0;
    unsigned ballot = __ballot_sync(0xffffffffu, taken);
    if (lane == 0)
      perWarp[warp] = __popc(ballot);
    Barrier::sync();

    int64_t row = *next + __popc(ballot & ((1u << lane) - 1));
    for (unsigned before = 0; before < warp; ++before)
      row += perWarp[before];
    if (slot < slots)
      rows[slot] = taken ? row : -1;
    Barrier::sync();

    if (thread.index == 0)
      for (unsigned each = 0; each < thread.threads / 32; ++each)
        *next += perWarp[each];
    Barrier::sync();
  }
}

/// Writes three words about the tile's buckets to `sums`, starting at
/// `sums[3 * tile]`: how many rows the buckets hold, the most rows that any
/// one bucket holds, and how many buckets hold a row.
template <class Barrier>
__device__ inline void meldSumJoinBuckets(const int64_t *counts, int64_t buckets, int64_t *sums,
                                          MeldTileThread thread,
                                          MeldSumJoinBucketsScratch *scratch) {
  if (thread.index == 0) {
    scratch->held = 0;
    scratch->most = 0;
    scratch->filled = 0;
  }
  Barrier::sync();

  int64_t first = thread.tile * thread.threads * thread.rounds;
  unsigned long long lanesHeld = 0;
  long long lanesMost = 0;
  unsigned long long lanesFilled = 0;
  for (int64_t round = 0; round < thread.rounds; ++round) {
    int64_t bucket = first + round * thread.threads + thread.index;
    int64_t count = bucket < buckets ? counts[bucket] : 0;
    lanesHeld += count;
    lanesMost = count > lanesMost ? count : lanesMost;
    lanesFilled += count > 0;
  }
  atomicAdd(&scratch->held, lanesHeld);
  atomicMax(&scratch->most, lanesMost);
  atomicAdd(&scratch->filled, lanesFilled);
  Barrier::sync();

  if (thread.index == 0) {
    sums[3 * thread.tile] = static_cast<int64_t>(scratch->held);
    sums[3 * thread.tile + 1] = scratch->most;
    sums[3 * thread.tile + 2] = static_cast<int64_t>(scratch->filled);
  }
}

/// Returns the sum of the values that the tile's threads before this one
/// passed, and sets `total` to the sum over all of the tile's threads.
/// Every thread of the tile has to call. `perWarp` points to one word for
/// each warp of the tile's threads, which the threads share.
template <class Barrier>
__device__ inline int64_t meldTileExclusiveSum(int64_t value, int64_t &total, MeldTileThread thread,
                                               int64_t *perWarp) {
  unsigned lane = thread.index & 31;
  unsigned warp = thread.index >> 5;

  int64_t inclusive = value;
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    int64_t below = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset)
      inclusive += below;
  }
  if (lane == 31)
    perWarp[warp] = inclusive;
  Barrier::sync();

  int64_t before = 0;
  total = 0;
  for (unsigned each = 0; each < thread.threads / 32; ++each) {
    if (each < warp)
      before += perWarp[each];
    total += perWarp[each];
  }
  Barrier::sync();
  return before + inclusive - value;
}

/// Writes to `offsets` where the ids of each of the tile's buckets start,
/// counting from `starts[tile]`, and writes the same number over the
/// bucket's count in `counts`. The last bucket of the table also writes
/// where its ids end, to `offsets[buckets]`. `perWarp` points to one word
/// for each warp of the tile's threads, which the threads share.
template <class Barrier>
__device__ inline void meldPlaceJoinBuckets(int64_t *counts, int64_t buckets, const int64_t *starts,
                                            int64_t *offsets, MeldTileThread thread,
                                            int64_t *perWarp) {
  int64_t next = starts[thread.tile];
  int64_t first = thread.tile * thread.threads * thread.rounds;
  for (int64_t round = 0; round < thread.rounds; ++round) {
    int64_t bucket = first + round * thread.threads + thread.index;
    int64_t count = bucket < buckets ? counts[bucket] : 0;
    int64_t total = 0;
    int64_t start = next + meldTileExclusiveSum<Barrier>(count, total, thread, perWarp);
    if (bucket < buckets) {
      offsets[bucket] = start;
      counts[bucket] = start;
      if (bucket == buckets - 1)
        offsets[buckets] = start + count;
    }
    next += total;
  }
}

#endif // MELD_RUNTIME_DEVICEFUNCTIONS_H
