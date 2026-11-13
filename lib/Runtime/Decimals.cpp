//===- Decimals.cpp - Wide decimals, as the runtime handles them ------===//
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

/// An unsigned 128-bit integer, as two halves.
struct UInt128 {
  uint64_t low, high;
};

MELD_RT UInt128 absoluteValue(uint64_t low, int64_t high) {
  auto upper = static_cast<uint64_t>(high);
  if (high >= 0)
    return {low, upper};
  return {~low + 1, ~upper + (low == 0)};
}

// The absolute value is narrowed to its top 64 bits, with any bit dropped
// below them kept as the lowest one, so converting those rounds as converting
// all of them would. Scaling back by powers of two is exact.
template <typename Float> MELD_RT Float toFloat(uint64_t low, int64_t high) {
  bool negative = high < 0;
  UInt128 value = absoluteValue(low, high);
  if (value.high == 0) {
    auto converted = static_cast<Float>(value.low);
    return negative ? -converted : converted;
  }

  int shift = bitWidth(value.high);
  uint64_t top = shift == 64 ? value.high : value.high << (64 - shift) | value.low >> shift;
  uint64_t dropped = shift == 64 ? value.low : value.low << (64 - shift);
  auto converted = static_cast<Float>(top | (dropped != 0));
  converted *= static_cast<Float>(uint64_t{1} << (shift / 2));
  converted *= static_cast<Float>(uint64_t{1} << (shift - shift / 2));
  return negative ? -converted : converted;
}

MELD_RT UInt128 multiply64(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__)
  return {a * b, __umul64hi(a, b)};
#else
  unsigned __int128 product = static_cast<unsigned __int128>(a) * b;
  return {static_cast<uint64_t>(product), static_cast<uint64_t>(product >> 64)};
#endif
}

MELD_RT bool operator<(UInt128 lhs, UInt128 rhs) {
  return lhs.high < rhs.high || (lhs.high == rhs.high && lhs.low < rhs.low);
}

MELD_RT UInt128 powerOfTen(int32_t digits) {
  UInt128 power{1, 0};
  for (int32_t digit = 0; digit < digits; ++digit) {
    UInt128 low = multiply64(power.low, 10);
    power = {low.low, power.high * 10 + low.high};
  }
  return power;
}

} // namespace

MELD_RT double meld_int128_to_double(uint64_t low, int64_t high) {
  return toFloat<double>(low, high);
}

MELD_RT float meld_int128_to_float(uint64_t low, int64_t high) { return toFloat<float>(low, high); }

MELD_RT int32_t meld_int128_product_fits(uint64_t aLow, int64_t aHigh, uint64_t bLow, int64_t bHigh,
                                         int32_t digits) {
  UInt128 a = absoluteValue(aLow, aHigh), b = absoluteValue(bLow, bHigh);
  if (a.high != 0 && b.high != 0)
    return 0;
  // One of the two cross terms is zero, so the product is the low halves'
  // with the other cross term above it.
  UInt128 low = multiply64(a.low, b.low);
  UInt128 cross = multiply64(a.high != 0 ? a.high : b.high, a.high != 0 ? b.low : a.low);
  uint64_t middle = low.high + cross.low;
  uint64_t top = cross.high + (middle < low.high);
  return top == 0 && UInt128{low.low, middle} < powerOfTen(digits);
}

MELD_RT int32_t meld_int128_sum_fits(uint64_t aLow, int64_t aHigh, uint64_t bLow, int64_t bHigh,
                                     int32_t digits) {
  uint64_t low = aLow + bLow;
  auto high = static_cast<int64_t>(static_cast<uint64_t>(aHigh) + static_cast<uint64_t>(bHigh) +
                                   (low < aLow));
  // Past 128 bits only when both have one sign and the sum the other.
  if ((aHigh < 0) == (bHigh < 0) && (high < 0) != (aHigh < 0))
    return 0;
  return absoluteValue(low, high) < powerOfTen(digits);
}

#if defined(__CUDA_ARCH__)

MELD_RT void meld_report_overflow(MeldStatus *status) {
  atomicCAS(status, meldStatusOk, meldStatusOverflow);
}

#else

MELD_RT void meld_report_overflow(MeldStatus *status) {
  if (*status == meldStatusOk)
    *status = meldStatusOverflow;
}

#endif
