//===- DeviceKernels.cu - What follows a launch, on the card ----*- CUDA -*-===//
//
// Part of Meld, under the Apache License v2.0.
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

#include <cstdint>

namespace {

__device__ int64_t globalIndex() {
  return static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ int64_t globalStride() { return static_cast<int64_t>(gridDim.x) * blockDim.x; }

/// The rounds of a block's lanes a tile of a group table's slots is, which
/// `DeviceKernels.cpp` sizes the grid by.
constexpr int64_t claimRounds = 16;

__device__ bool bitAt(const uint8_t *bits, int64_t index) {
  return (bits[index >> 3] >> (index & 7)) & 1;
}

/// Sets a bit of a bitmap other lanes are setting bits of too. The bitmap
/// is cleared beforehand and padded to a word.
__device__ void setBit(uint32_t *bits, int64_t index) {
  atomicOr(bits + (index >> 5), 1u << (index & 31));
}

} // namespace

extern "C" {

/// `rows` bits from bit `fromBit` of `from`, set at bit `toBit` on of `to`.
__global__ void meld_copy_bits(const uint8_t *from, int64_t fromBit, int64_t rows, uint32_t *to,
                               int64_t toBit) {
  for (int64_t row = globalIndex(); row < rows; row += globalStride())
    if (bitAt(from, fromBit + row))
      setBit(to, toBit + row);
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
  for (int64_t slot = globalIndex(); slot < slots; slot += globalStride()) {
    int64_t row = rows[slot];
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

/// Each taken slot's bit, set at its row of `to`, which arrives cleared.
/// As `MeldStringKey`.
struct StringKey {
  const uint8_t *bytes;
  int32_t length;
  uint32_t hash;
};

__global__ void meld_string_key_lengths(const StringKey *keys, const uint8_t *validity,
                                        int64_t rows, int32_t *lengths) {
  for (int64_t row = globalIndex(); row < rows; row += globalStride())
    lengths[row] = validity == nullptr || bitAt(validity, row) ? keys[row].length : 0;
}

__global__ void meld_copy_string_keys(const StringKey *keys, const int32_t *offsets, int64_t rows,
                                      uint8_t *chars) {
  for (int64_t row = globalIndex(); row < rows; row += globalStride()) {
    int32_t length = offsets[row + 1] - offsets[row];
    for (int32_t byte = 0; byte < length; ++byte)
      chars[offsets[row] + byte] = keys[row].bytes[byte];
  }
}

__global__ void meld_gather_bits(const uint8_t *from, const int64_t *rows, int64_t slots,
                                 uint32_t *to) {
  for (int64_t slot = globalIndex(); slot < slots; slot += globalStride()) {
    int64_t row = rows[slot];
    if (row >= 0 && bitAt(from, slot))
      setBit(to, row);
  }
}

} // extern "C"
