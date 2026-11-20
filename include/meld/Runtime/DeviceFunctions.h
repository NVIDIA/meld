//===- DeviceFunctions.h - Meld's device work, as functions ------*- CUDA -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The work of the kernels in `DeviceKernels.cu` that handle one row or one
// slot per GPU thread, written as functions.
//
// Each kernel in `DeviceKernels.cu` calls one of these functions and gives
// it the rows that the kernel's grid assigns to the calling thread. A kernel
// that is not Meld's can include this header and call the same functions
// with rows that it chooses itself. That is how the work runs inside a
// kernel that stays on the GPU, where Meld cannot launch a kernel of its
// own.
//
// A function keeps nothing between calls, so a caller may split a range of
// rows over several calls. Every row has to be passed exactly once: several
// of the functions add to counters, and a row passed twice is counted twice.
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

#endif // MELD_RUNTIME_DEVICEFUNCTIONS_H
