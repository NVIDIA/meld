//===- GroupTable.cpp - Grouping a row, as the runtime does it --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/GroupTable.h"

#include <cstring>

namespace {

//===----------------------------------------------------------------------===//
// Bits, and values in the low bits of a word
//===----------------------------------------------------------------------===//

/// A bit of an Arrow bitmap: bit `index` of the buffer is bit `index % 8`
/// of byte `index / 8`.
bool bitAt(const uint8_t *bitmap, int64_t index) {
  return ((bitmap[index >> 3] >> (index & 7)) & 1) != 0;
}

void setBitTo(uint8_t *bitmap, int64_t index, bool value) {
  auto mask = static_cast<uint8_t>(uint8_t{1} << (index & 7));
  uint8_t &byte = bitmap[index >> 3];
  byte = static_cast<uint8_t>(value ? byte | mask : byte & ~mask);
}

/// Whether the `position`th value of a row is NULL.
bool nullAt(uint64_t nulls, int32_t position) { return ((nulls >> position) & 1) != 0; }

/// A slot's value, in the low bits of a word and zero above them. Meld
/// targets little-endian machines only, so a value's bytes are the low
/// bytes of the word, which is also how the generated code reads it.
uint64_t wordAt(const MeldColumn &column, int64_t slot) {
  if (column.bytes == 0)
    return bitAt(static_cast<const uint8_t *>(column.values), slot) ? 1 : 0;

  uint64_t word = 0;
  std::memcpy(&word, static_cast<const uint8_t *>(column.values) + slot * column.bytes,
              static_cast<size_t>(column.bytes));
  return word;
}

void writeWord(const MeldColumn &column, int64_t slot, uint64_t word) {
  if (column.bytes == 0) {
    setBitTo(static_cast<uint8_t *>(column.values), slot, word != 0);
    return;
  }

  std::memcpy(static_cast<uint8_t *>(column.values) + slot * column.bytes, &word,
              static_cast<size_t>(column.bytes));
}

//===----------------------------------------------------------------------===//
// Keys
//===----------------------------------------------------------------------===//

/// `word` with every one of its bits stirred into every other: Murmur3's
/// finaliser, two multiplications by constants with no pattern to them,
/// each followed by folding the high bits down over the low ones. Keys
/// arrive in ranges and runs, and a table indexed by the low bits of
/// something that is not stirred puts all of them in a handful of slots.
uint64_t mixWord(uint64_t word) {
  word ^= word >> 33;
  word *= 0xff51afd7ed558ccdULL;
  word ^= word >> 33;
  word *= 0xc4ceb9fe1a85ec53ULL;
  word ^= word >> 33;
  return word;
}

/// Where in the table `keys` wants to be, before any probing.
int64_t hashSlot(const MeldGroupTable &table, const uint64_t *keys) {
  uint64_t hash = 0;
  for (int32_t key = 0; key < table.keyCount; ++key) {
    hash ^= keys[key];
    hash = mixWord(hash);
  }

  // The capacity is a power of two, so the slot a hash lands in is its low
  // bits and no division is needed to find it.
  return static_cast<int64_t>(hash & static_cast<uint64_t>(table.slots - 1));
}

/// Whether the group in `slot` is the one `keys` names.
bool keysMatch(const MeldGroupTable &table, int64_t slot, const uint64_t *keys, uint64_t nulls) {
  for (int32_t key = 0; key < table.keyCount; ++key) {
    const MeldColumn &column = table.columns[key];

    // NULL is a group like any other, which is what grouping asks and not
    // what a comparison answers: two rows are in one group when both
    // their keys are NULL, whatever sits in the payload beside them, and
    // a NULL is in no group with a value.
    bool storedNull = column.validity != nullptr && !bitAt(column.validity, slot);
    if (storedNull != nullAt(nulls, key))
      return false;
    if (storedNull)
      continue;

    if (wordAt(column, slot) != keys[key])
      return false;
  }
  return true;
}

/// Makes `slot` the group's. Its keys are written once, and they are what
/// the next row of the group finds and what the scan-out answers with. Its
/// measures start at the identity of their aggregate, with the validity
/// bits the buffers arrived with, which are clear and say no value has
/// been seen yet.
void claimSlot(const MeldGroupTable &table, int64_t slot, const uint64_t *keys, uint64_t nulls,
               const uint64_t *measures) {
  for (int32_t key = 0; key < table.keyCount; ++key) {
    const MeldColumn &column = table.columns[key];
    writeWord(column, slot, keys[key]);
    if (column.validity != nullptr)
      setBitTo(column.validity, slot, !nullAt(nulls, key));
  }
  for (int32_t column = table.keyCount; column < table.columnCount; ++column)
    writeWord(table.columns[column], slot, measures[column - table.keyCount]);

  setBitTo(table.occupancy, slot, true);
}

int64_t slotFor(const MeldGroupTable &table, const uint64_t *keys, uint64_t nulls,
                const uint64_t *measures) {
  // Linear probing: from where the hash lands, walk on while the slots are
  // taken by other groups. The walk ends because the table has room for
  // more slots than the chunk has rows, so some slot is always free.
  int64_t mask = table.slots - 1;
  for (int64_t slot = hashSlot(table, keys);; slot = (slot + 1) & mask) {
    if (!bitAt(table.occupancy, slot)) {
      claimSlot(table, slot, keys, nulls, measures);
      return slot;
    }
    if (keysMatch(table, slot, keys, nulls))
      return slot;
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// What the generated code calls
//===----------------------------------------------------------------------===//

int64_t meld_group_slot(const MeldGroupTable *table, const uint64_t *keyWords, uint64_t keyNulls,
                        const uint64_t *measureWords) {
  // Beside a NULL is whatever the row happened to hold, which is not the
  // same thing beside every NULL, so the word is dropped and the flag
  // alone tells the group. It shares a word with a zero key, which costs a
  // probe and not an answer.
  uint64_t keys[meldMaxGroupKeys];
  for (int32_t key = 0; key < table->keyCount; ++key)
    keys[key] = nullAt(keyNulls, key) ? 0 : keyWords[key];

  return slotFor(*table, keys, keyNulls, measureWords);
}

int64_t meld_group_compact(const MeldGroupTable *table) {
  // The slots holding a group are scattered over the table, and the rows a
  // unit answers with start at the front of the buffers and touch. So each
  // group is moved down over the free slots ahead of it, which is safe
  // because a group only ever moves to a slot the scan has already been
  // past: nothing is written over before it has been read.
  int64_t written = 0;
  for (int64_t slot = 0; slot < table->slots; ++slot) {
    if (!bitAt(table->occupancy, slot))
      continue;

    if (slot != written)
      for (int32_t index = 0; index < table->columnCount; ++index) {
        const MeldColumn &column = table->columns[index];
        writeWord(column, written, wordAt(column, slot));
        if (column.validity != nullptr)
          setBitTo(column.validity, written, bitAt(column.validity, slot));
      }
    ++written;
  }
  return written;
}
