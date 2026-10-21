//===- RangeGroupSlot.cpp - The slot a key belongs in -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What the generated code calls. It is in this application and not in
// Meld's runtime, and the JIT finds it anyway: generated code resolves the
// functions it calls out of the process it runs in, so a program that
// links this has it.
//
//===----------------------------------------------------------------------===//

#include "RangeTable.h"

#include "meld/Runtime/Column.h"

int64_t meld_range_group_slot(const MeldRangeTable *range, MeldStatus *status, uint64_t key,
                              bool keyIsNull, const uint64_t *measureWords) {
  const MeldGroupTable &table = range->table;

  // A NULL is not a number and so is in no range of them. Reported as a
  // table with no room, that being the only thing a unit can say about a
  // row it found no slot for.
  if (keyIsNull) {
    *status = meldStatusGroupTableFull;
    return meldNoGroupSlot;
  }

  uint64_t slot = key - static_cast<uint64_t>(range->low);
  if (slot >= static_cast<uint64_t>(table.slots)) {
    *status = meldStatusGroupTableFull;
    return meldNoGroupSlot;
  }

  auto index = static_cast<int64_t>(slot);
  auto *claims = static_cast<uint8_t *>(table.claims);

  // One thread to a table on this target, so taking a slot is setting a
  // bit and nothing more. A shared table is where claiming gets hard.
  if (!meldBitAt(claims, index)) {
    meldSetBitTo(claims, index, true);

    // The key of a slot is known without any row having arrived, but it is
    // written here rather than up front because up front is every slot,
    // and most of them will hold no group.
    meldWriteWord(table.columns[0], index, key);
    if (table.columns[0].validity)
      meldSetBitTo(table.columns[0].validity, index, true);

    // The measures start where folding into them changes nothing. Their
    // validity bits stay clear: a measure no row reaches is NULL, whatever
    // it was started at.
    for (int32_t column = table.keyCount; column < table.columnCount; ++column)
      meldWriteWord(table.columns[column], index, measureWords[column - table.keyCount]);
  }

  return index;
}
