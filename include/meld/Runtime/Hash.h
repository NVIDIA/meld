//===- Hash.h - Where a row's keys land --------------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The one hash Meld's tables are indexed by. There is one because the two
// ends of a table have to agree on it: a join's build side is sorted into
// buckets on the host and probed in a unit, and a key that hashed one way
// going in and another coming out would find an empty bucket and answer
// with nothing.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_HASH_H
#define MELD_RUNTIME_HASH_H

#include "meld/Runtime/Column.h"

#include <cstdint>

/// `word` with every one of its bits stirred into every other: Murmur3's
/// finaliser, two multiplications by constants with no pattern to them,
/// each followed by folding the high bits down over the low ones. Keys
/// arrive in ranges and runs, and a table indexed by the low bits of
/// something that is not stirred puts all of them in a handful of slots.
MELD_RT inline uint64_t meldMixWord(uint64_t word) {
  word ^= word >> 33;
  word *= 0xff51afd7ed558ccdULL;
  word ^= word >> 33;
  word *= 0xc4ceb9fe1a85ec53ULL;
  word ^= word >> 33;
  return word;
}

/// The hash of a row's `count` keys, each already a word. Stirred one
/// after another rather than all at once, so that which key a value sits
/// in tells two rows apart: `(1, 2)` and `(2, 1)` are different rows.
MELD_RT inline uint64_t meldHashKeys(const uint64_t *keys, int32_t count) {
  uint64_t hash = 0;
  for (int32_t key = 0; key < count; ++key) {
    hash ^= keys[key];
    hash = meldMixWord(hash);
  }
  return hash;
}

#endif // MELD_RUNTIME_HASH_H
