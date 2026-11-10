//===- Strings.h - Comparing strings, as the runtime does it ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What generated code calls to look at the bytes of a string, which it
// hands over as it holds one: where the bytes are and how many there are.
// Nothing about a plan changes how this is done, so it is compiled once
// here rather than into every unit.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_STRINGS_H
#define MELD_RUNTIME_STRINGS_H

#include "meld/Runtime/Column.h"

#include <cstdint>

extern "C" {

/// Whether the `lhsLength` bytes at `lhs` sort before, with or after the
/// `rhsLength` bytes at `rhs`, as a value below, at or above zero: by their
/// bytes as unsigned ones, and then by their lengths, as DuckDB orders
/// VARCHAR.
MELD_RT int32_t meld_compare_strings(const uint8_t *lhs, int32_t lhsLength, const uint8_t *rhs,
                                     int32_t rhsLength);

} // extern "C"

#endif // MELD_RUNTIME_STRINGS_H
