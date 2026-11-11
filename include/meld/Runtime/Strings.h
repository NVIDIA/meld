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

/// Whether the `length` bytes at `text` match the `patternLength` bytes at
/// `pattern` as SQL's LIKE matches them: `%` standing for any run of bytes,
/// `_` for any one byte, and every other byte for itself. There is no
/// escape, as there is none in DuckDB unless a query asks for one.
///
/// One byte and not one character, as DuckDB matches, so `_` matches one
/// byte of a character UTF-8 writes in several. The pattern is an argument
/// rather than compiled in, so that queries differing only in it share
/// their code.
MELD_RT int32_t meld_like(const uint8_t *text, int32_t length, const uint8_t *pattern,
                          int32_t patternLength);

/// Whether the `length` bytes at `text` hold the `neededLength` bytes at
/// `needed` somewhere among them.
MELD_RT int32_t meld_contains(const uint8_t *text, int32_t length, const uint8_t *needed,
                              int32_t neededLength);

/// The bytes of the `length` at `text` that DuckDB's `substring(text,
/// offset, count)` picks, counting characters as UTF-8 writes them: the
/// first of them in the low 32 bits of the answer, and how many there are
/// in the high 32. `offset` counts from 1, or back from the end when it is
/// negative, and 0 is the place before the first character; a negative
/// `count` takes the characters before `offset` rather than from it. What
/// falls outside the text is not picked.
MELD_RT uint64_t meld_substring(const uint8_t *text, int32_t length, int64_t offset, int64_t count);

} // extern "C"

#endif // MELD_RUNTIME_STRINGS_H
