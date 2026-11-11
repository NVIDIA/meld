//===- Decimals.cpp - Converting wide decimals, as the runtime does it ---===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/Decimals.h"

namespace {

MELD_RT int bitWidth(uint64_t value) {
  int width = 0;
  for (int step = 32; step > 0; step /= 2) {
    if (value >> step) {
      value >>= step;
      width += step;
    }
  }
  return width + static_cast<int>(value);
}

// The magnitude is narrowed to its top 64 bits, with any bit dropped below
// them kept as the lowest one, so converting those rounds as converting all
// of them would. Scaling back by powers of two is exact.
template <typename Float> MELD_RT Float toFloat(uint64_t low, int64_t high) {
  bool negative = high < 0;
  auto upper = static_cast<uint64_t>(high);
  if (negative) {
    low = ~low + 1;
    upper = ~upper + (low == 0);
  }
  if (upper == 0) {
    auto magnitude = static_cast<Float>(low);
    return negative ? -magnitude : magnitude;
  }

  int shift = bitWidth(upper);
  uint64_t top = shift == 64 ? upper : upper << (64 - shift) | low >> shift;
  uint64_t dropped = shift == 64 ? low : low << (64 - shift);
  auto magnitude = static_cast<Float>(top | (dropped != 0));
  magnitude *= static_cast<Float>(uint64_t{1} << (shift / 2));
  magnitude *= static_cast<Float>(uint64_t{1} << (shift - shift / 2));
  return negative ? -magnitude : magnitude;
}

} // namespace

MELD_RT double meld_int128_to_double(uint64_t low, int64_t high) {
  return toFloat<double>(low, high);
}

MELD_RT float meld_int128_to_float(uint64_t low, int64_t high) { return toFloat<float>(low, high); }
