//===- Decimals.h - Wide decimals, as the runtime handles them --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What generated code calls to bring a decimal held in 128 bits to a float,
// and to check an arithmetic on such decimals for overflow. LLVM does both
// with library routines that a device does not have, so the runtime does
// them in 64-bit pieces instead.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_DECIMALS_H
#define MELD_RUNTIME_DECIMALS_H

#include "meld/Runtime/Column.h"
#include "meld/Runtime/Status.h"

#include <cstdint>

extern "C" {

/// The double nearest the 128-bit integer whose halves are `low` and `high`.
MELD_RT double meld_int128_to_double(uint64_t low, int64_t high);

/// The float nearest the 128-bit integer whose halves are `low` and `high`.
MELD_RT float meld_int128_to_float(uint64_t low, int64_t high);

/// Whether the exact product of two 128-bit integers, given by their halves,
/// has fewer than `digits` digits: 1 if so, else 0.
MELD_RT int32_t meld_int128_product_fits(uint64_t aLow, int64_t aHigh, uint64_t bLow, int64_t bHigh,
                                         int32_t digits);

/// The same for their exact sum.
MELD_RT int32_t meld_int128_sum_fits(uint64_t aLow, int64_t aHigh, uint64_t bLow, int64_t bHigh,
                                     int32_t digits);

/// Says in `status` that an arithmetic overflowed, unless it says something
/// already.
MELD_RT void meld_report_overflow(MeldStatus *status);

} // extern "C"

#endif // MELD_RUNTIME_DECIMALS_H
