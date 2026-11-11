//===- Decimals.h - Converting wide decimals, as the runtime does it -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What generated code calls to bring a decimal held in 128 bits to a float.
// LLVM converts such an integer with a library routine that a device does
// not have, so the runtime does it in 64-bit pieces instead.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_DECIMALS_H
#define MELD_RUNTIME_DECIMALS_H

#include "meld/Runtime/Column.h"

#include <cstdint>

extern "C" {

/// The double nearest the 128-bit integer whose halves are `low` and `high`.
MELD_RT double meld_int128_to_double(uint64_t low, int64_t high);

/// The float nearest the 128-bit integer whose halves are `low` and `high`.
MELD_RT float meld_int128_to_float(uint64_t low, int64_t high);

} // extern "C"

#endif // MELD_RUNTIME_DECIMALS_H
