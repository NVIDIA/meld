//===- GroupTable.h - Grouping a row, as the runtime does it ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What generated code calls to group a row, and what it has to say about
// the table to be understood.
//
// The table is the output buffers themselves: a slot is a row of the
// answer, the key columns hold the group's keys and the measure columns its
// running totals. A unit hands over a row's keys and is told which slot
// they belong in; finding that slot, claiming it for a group the table does
// not have yet, and squeezing the slots back into rows at the end are here,
// in ordinary C++, rather than emitted into the unit.
//
// The line between the two is what each end knows. None of this depends on
// the plan: it moves bytes between buffers whose widths it is told, and the
// bytes could mean anything. Everything that depends on what they mean —
// which key is the same value as which, and what adding a row to a running
// total comes to — is arithmetic on a typed value, and the unit has that
// value in a register already, so it does it there.
//
// A table spans every fragment the call that fills it was handed, which is
// the point of a unit being handed several: a group met in two of them is
// one group of one table, rather than a group of each with the two left to
// be folded together afterwards.
//
// Whether a table is shared is the one thing the two kinds of machine
// disagree about. A CPU thread has its table to itself — it is the only
// one reading its fragments, and it writes only its own buffers — so it
// takes a slot by setting a bit of a bitmap, and pays nothing for company
// it does not have. Every lane of a GPU launch reaches into the one table,
// so a slot there is taken with a single atomic on a word of its own and
// its keys are published behind a fence: until they are, a lane that finds
// the slot waits rather than comparing against keys that have not landed.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_GROUPTABLE_H
#define MELD_RUNTIME_GROUPTABLE_H

#include "meld/Runtime/Status.h"

#include <cstdint>

/// Marks a function the runtime is compiled twice over, once for each kind
/// of machine that calls it. A device compiler has to be told, and a host
/// compiler has never heard of the question.
#if defined(__CUDACC__)
#define MELD_RT __host__ __device__
#else
#define MELD_RT
#endif

/// What one slot's claim takes where the table is shared and a slot has to
/// be taken with a single atomic: 16 bits, the narrowest a card will
/// compare and exchange.
using MeldSlotClaim = uint16_t;

/// One column of the table, which is one column of the answer.
struct MeldColumn {
  /// The values buffer, laid out as Arrow lays it out: one element per
  /// slot, except a boolean column, which is a bitmap.
  void *values;

  /// The validity bitmap, or null when the column's type admits no NULL.
  uint8_t *validity;

  /// How many bytes one value takes in `values`, or zero when the column
  /// is the bitmap a boolean is held in. It is the width and not the type,
  /// because moving a value is all that is done with one here.
  int32_t bytes;
};

/// The table a grouped unit fills in, as the runtime that allocated it
/// describes it. A unit is handed this and passes it back unread.
struct MeldGroupTable {
  /// Every column of the answer, the grouping keys first and the measures
  /// after them.
  const MeldColumn *columns;

  /// How many there are of them.
  int32_t columnCount;

  /// How many of the columns are grouping keys, which is what a slot is
  /// found by. The rest are the unit's to fill in.
  int32_t keyCount;

  /// Which slots hold a group. The keys cannot say this themselves: every
  /// bit pattern in a column is a value somebody might group by.
  ///
  /// How it says so is the one thing about a table that differs by side,
  /// and it is why this is untyped. A table one thread has to itself is a
  /// bitmap, one bit per slot. A table shared by a launch is an array of
  /// `MeldSlotClaim`, one word per slot, because a slot there is taken
  /// with a single atomic and a word is the narrowest a card will compare
  /// and exchange. Either arrives cleared, which is an empty table.
  void *claims;

  /// How many slots there are, always a power of two.
  int64_t slots;

  /// How many slots a probe may look at before giving up. Bounded because
  /// every lane probes at once, and being sure a table has no room left
  /// would cost a walk of all of it per lane in flight.
  int64_t probeLimit;
};

namespace mlir::meld {

/// Moves the slots that hold a group down to the front of the columns and
/// answers with how many there were. A table is sparse by construction and
/// the rows a unit answers with have to be next to each other.
///
/// This one is not compiled for the device, and cannot be: it moves a slot
/// down over the free slots ahead of it, which is only safe because one
/// thread walks the table in order. Many threads at once would write over
/// slots the others have not read. A table a launch built is compacted
/// here too, once it is back, by this very function — which is what
/// `meld_group_claims_from_launch` is for.
int64_t compactGroupTable(const MeldGroupTable &table);

} // namespace mlir::meld

/// How many keys one grouped unit may group by. A row's NULL flags are
/// handed over as a word of bits, and this is how many fit.
inline constexpr int32_t meldMaxGroupKeys = 64;

/// What `meld_group_slot` answers when the table had no room. Negative, so
/// that generated code tells it from a slot by the sign.
inline constexpr int64_t meldNoGroupSlot = -1;

extern "C" {

/// The slot holding the group `keyWords` names, claiming a free one for it
/// if the table does not have it yet. A claimed slot has its keys written
/// and its measures started at `measureWords`, one word per measure column
/// in the order the columns come in, with their validity bits left clear:
/// a measure that goes on to see no value at all is NULL, whatever it was
/// started at.
///
/// Or `meldNoGroupSlot` where the table had no room, having put
/// `meldStatusGroupTableFull` in `status` for the host to find.
///
/// Starting them is the runtime's rather than the unit's because it has to
/// happen while the slot is still the claimer's alone. What to start them
/// at is the unit's to say: it is the identity of the aggregate, which is
/// a value of a type, and only the unit knows the type.
///
/// A key arrives as the low bits of its value and nothing else, and
/// `keyNulls` says which of them are NULL, one bit each, low bit first. The
/// word beside a NULL is not read, and the words are compared as they
/// arrive, so two keys that are to count as one value have to arrive
/// spelled the same way — which is what the unit canonicalising a float
/// key is for.
MELD_RT int64_t meld_group_slot(const MeldGroupTable *table, MeldStatus *status,
                                const uint64_t *keyWords, uint64_t keyNulls,
                                const uint64_t *measureWords);

/// The claims a launch left, written into `bits` as the host says which
/// slots hold a group: one bit per slot in place of the word per slot a
/// shared table takes. `bits` is `(slots + 7) / 8` bytes.
void meld_group_claims_from_launch(uint8_t *bits, const MeldSlotClaim *claims, int64_t slots);

} // extern "C"

#endif // MELD_RUNTIME_GROUPTABLE_H
