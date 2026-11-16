//===- Column.h - A column as the runtime reads it --------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What the runtime is told about a column, and the whole of what it does
// with one: take a value out of a slot, put one in, and ask whether the
// slot holds anything at all.
//
// It is told a width and never a type. What a value means is the plan's
// business and the generated code's, which has the value in a register
// under its own type already; moving it from one slot to another is this,
// and the bytes could mean anything.
//
// Every table the runtime keeps is read this way — the groups of an
// aggregation and the rows of a join's build side alike — which is why
// this is here rather than in either of them.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_COLUMN_H
#define MELD_RUNTIME_COLUMN_H

#include <cstdint>
#include <cstring>

/// Marks a function the runtime is compiled twice over, once for each kind
/// of machine that calls it. A device compiler has to be told, and a host
/// compiler has never heard of the question.
#if defined(__CUDACC__)
#define MELD_RT __host__ __device__
#else
#define MELD_RT
#endif

/// One column of a table the runtime keeps.
struct MeldColumn {
  /// The values buffer, laid out as Arrow lays it out: one element per
  /// slot, except a boolean column, which is a bitmap.
  void *values;

  /// The validity bitmap, or null when the column's type admits no NULL.
  uint8_t *validity;

  /// How many bytes one value takes in `values`, or zero when the column
  /// is the bitmap a boolean is held in. It is the width and not the type,
  /// because values are only copied and compared by their bits.
  int32_t bytes;

  /// Whether the values are `MeldStringKey`s. Other values are compared by
  /// their bits; a string key by the bytes it points to.
  bool strings;
};

/// A string key as a group table holds it: the bytes of the first row of
/// the group, which outlive the launch, and their hash.
struct MeldStringKey {
  const uint8_t *bytes;
  int32_t length;
  uint32_t hash;
};

static_assert(sizeof(MeldStringKey) == 16, "a string key is handed over as two words");

/// A bit of an Arrow bitmap: bit `index` of the buffer is bit `index % 8`
/// of byte `index / 8`.
MELD_RT inline bool meldBitAt(const uint8_t *bitmap, int64_t index) {
  return ((bitmap[index >> 3] >> (index & 7)) & 1) != 0;
}

MELD_RT inline void meldSetBitTo(uint8_t *bitmap, int64_t index, bool value) {
#if defined(__CUDA_ARCH__)
  auto *word = reinterpret_cast<unsigned int *>(bitmap) + (index >> 5);
  unsigned int mask = 1u << (index & 31);
  if (value)
    atomicOr(word, mask);
  else
    atomicAnd(word, ~mask);
#else
  auto mask = static_cast<uint8_t>(uint8_t{1} << (index & 7));
  uint8_t &byte = bitmap[index >> 3];
  byte = static_cast<uint8_t>(value ? byte | mask : byte & ~mask);
#endif
}

/// Whether the slot holds a value rather than a NULL. A column whose type
/// admits no NULL has no bitmap and every slot of it holds one.
MELD_RT inline bool meldIsValid(const MeldColumn &column, int64_t slot) {
  return column.validity == nullptr || meldBitAt(column.validity, slot);
}

/// A slot's value, in the low bits of a word and zero above them, or of a
/// 128-bit value its low word. Meld targets little-endian machines only, so
/// a value's bytes are the low bytes of the word, which is also how the
/// generated code reads it.
MELD_RT inline uint64_t meldWordAt(const MeldColumn &column, int64_t slot) {
  if (column.bytes == 0)
    return meldBitAt(static_cast<const uint8_t *>(column.values), slot) ? 1 : 0;

  uint64_t word = 0;
  std::memcpy(&word, static_cast<const uint8_t *>(column.values) + slot * column.bytes,
              static_cast<size_t>(column.bytes < 8 ? column.bytes : 8));
  return word;
}

MELD_RT inline void meldWriteWord(const MeldColumn &column, int64_t slot, uint64_t word) {
  if (column.bytes == 0) {
    meldSetBitTo(static_cast<uint8_t *>(column.values), slot, word != 0);
    return;
  }

  std::memcpy(static_cast<uint8_t *>(column.values) + slot * column.bytes, &word,
              static_cast<size_t>(column.bytes));
}

/// How many words a value of the column is handed over in: one, or two
/// for a 128-bit value, low word first.
MELD_RT inline int32_t meldWordsOf(const MeldColumn &column) { return column.bytes > 8 ? 2 : 1; }

/// Writes the value `words` holds, which takes `meldWordsOf` of them.
MELD_RT inline void meldWriteWords(const MeldColumn &column, int64_t slot, const uint64_t *words) {
  if (column.bytes <= 8) {
    meldWriteWord(column, slot, words[0]);
    return;
  }
  std::memcpy(static_cast<uint8_t *>(column.values) + slot * column.bytes, words,
              static_cast<size_t>(column.bytes));
}

/// Copies the value at slot `from` over the one at slot `to`.
MELD_RT inline void meldCopyValue(const MeldColumn &column, int64_t to, int64_t from) {
  auto *values = static_cast<uint8_t *>(column.values);
  if (column.bytes == 0) {
    meldSetBitTo(values, to, meldBitAt(values, from));
    return;
  }
  std::memcpy(values + to * column.bytes, values + from * column.bytes,
              static_cast<size_t>(column.bytes));
}

#endif // MELD_RUNTIME_COLUMN_H
