//===- Strings.cpp - Comparing strings, as the runtime does it -----------===//
//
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

/// Whether `byte` starts a character rather than continuing one.
MELD_RT static bool startsCharacter(uint8_t byte) { return (byte & 0xC0) != 0x80; }

/// The byte after the character starting at byte `at` of the `length` at
/// `text`.
MELD_RT static int32_t afterCharacter(const uint8_t *text, int32_t length, int32_t at) {
  do
    ++at;
  while (at < length && !startsCharacter(text[at]));
  return at;
}

// Bytes are matched left to right, but for a `_`, which stands for one
// character, and a `%`, which is first taken to stand for nothing. When the
// bytes after it stop matching, the last `%` met is made to stand for one
// character more and the match resumes after it. Only the last one ever
// needs to give: whatever an earlier `%` would take, the later one can take
// instead, so a pattern of any number of them is matched in time
// proportional to the bytes times the pattern, with no stack. Every other
// byte of the pattern is matched as it is, which matches whole characters
// where the match starts at one, as a character's first byte is never one
// that continues another.
MELD_RT int32_t meld_like(const uint8_t *text, int32_t length, const uint8_t *pattern,
                          int32_t patternLength) {
  int32_t at = 0, patternAt = 0;
  int32_t lastPercent = -1, resumeAt = 0;
  while (at < length) {
    if (patternAt < patternLength && pattern[patternAt] == '%') {
      lastPercent = patternAt++;
      resumeAt = at;
    } else if (patternAt < patternLength && pattern[patternAt] == '_') {
      at = afterCharacter(text, length, at);
      ++patternAt;
    } else if (patternAt < patternLength && pattern[patternAt] == text[at]) {
      ++at;
      ++patternAt;
    } else if (lastPercent >= 0) {
      patternAt = lastPercent + 1;
      at = resumeAt = afterCharacter(text, length, resumeAt);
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

/// The byte character `character` of the `length` at `text` starts at, or
/// `length` when there are not that many.
MELD_RT static int32_t byteOfCharacter(const uint8_t *text, int32_t length, int64_t character) {
  for (int32_t at = 0; at < length; ++at)
    if (startsCharacter(text[at]) && character-- == 0)
      return at;
  return length;
}

// The characters picked are first found as a range [start, end) of them,
// and only then as bytes, which takes one pass from the front, and one more
// to count them when `offset` counts from the end.
MELD_RT uint64_t meld_substring(const uint8_t *text, int32_t length, int64_t offset,
                                int64_t count) {
  int64_t start = offset > 0 ? offset - 1 : offset;
  if (offset == 0)
    --count;
  if (count == 0 || (offset == 0 && count < 0))
    return 0;
  int64_t end = count > 0 ? start + count : start;
  if (count < 0)
    start += count;
  if (offset < 0) {
    int64_t characters = 0;
    for (int32_t at = 0; at < length; ++at)
      characters += startsCharacter(text[at]);
    start += characters;
    end += characters;
  }
  start = start < 0 ? 0 : start;
  if (end <= start)
    return 0;

  int32_t first = byteOfCharacter(text, length, start);
  int32_t taken = byteOfCharacter(text + first, length - first, end - start);
  return static_cast<uint64_t>(static_cast<uint32_t>(taken)) << 32 | static_cast<uint32_t>(first);
}
