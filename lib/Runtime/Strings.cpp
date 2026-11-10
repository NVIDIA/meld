//===- Strings.cpp - Comparing strings, as the runtime does it -----------===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/Strings.h"

MELD_RT int32_t meld_compare_strings(const uint8_t *lhs, int32_t lhsLength, const uint8_t *rhs,
                                     int32_t rhsLength) {
  int32_t shorter = lhsLength < rhsLength ? lhsLength : rhsLength;
  for (int32_t at = 0; at < shorter; ++at)
    if (lhs[at] != rhs[at])
      return lhs[at] < rhs[at] ? -1 : 1;
  return lhsLength < rhsLength ? -1 : lhsLength > rhsLength ? 1 : 0;
}

// Bytes are matched left to right, and a `%` is first taken to stand for
// nothing. When the bytes after it stop matching, the last `%` met is made
// to stand for one byte more and the match resumes after it. Only the last
// one ever needs to give: whatever an earlier `%` would take, the later one
// can take instead, so a pattern of any number of them is matched in time
// proportional to the bytes times the pattern, with no stack.
MELD_RT int32_t meld_like(const uint8_t *text, int32_t length, const uint8_t *pattern,
                          int32_t patternLength) {
  int32_t at = 0, patternAt = 0;
  int32_t lastPercent = -1, resumeAt = 0;
  while (at < length) {
    if (patternAt < patternLength && pattern[patternAt] == '%') {
      lastPercent = patternAt++;
      resumeAt = at;
    } else if (patternAt < patternLength &&
               (pattern[patternAt] == '_' || pattern[patternAt] == text[at])) {
      ++at;
      ++patternAt;
    } else if (lastPercent >= 0) {
      patternAt = lastPercent + 1;
      at = ++resumeAt;
    } else {
      return 0;
    }
  }
  while (patternAt < patternLength && pattern[patternAt] == '%')
    ++patternAt;
  return patternAt == patternLength;
}

MELD_RT int32_t meld_contains(const uint8_t *text, int32_t length, const uint8_t *needed,
                              int32_t neededLength) {
  for (int32_t start = 0; start + neededLength <= length; ++start) {
    int32_t matched = 0;
    while (matched < neededLength && text[start + matched] == needed[matched])
      ++matched;
    if (matched == neededLength)
      return 1;
  }
  return 0;
}
