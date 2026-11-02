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

} // extern "C"
