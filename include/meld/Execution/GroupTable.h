//===- GroupTable.h - What the core decides about a group table -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// How a grouped unit reads its output buffers, and the room they are
// given over the rows it is handed.
//
// A grouped aggregation has to keep one running total per group, and it
// keeps them where those totals are going anyway — in the output buffers
// themselves, read as a hash table rather than as a list of rows. A slot
// is a row: a group's keys are the key columns of that row and its
// running totals the measure columns, so nothing has to be copied from
// one place to another, and a measure needs no separate flag saying
// whether it has seen a row, because its validity bit already says so.
// Whoever ran the unit finishes by moving the slots it used down to the
// front, and that is how many rows there were.
//
// The rows are every row of every fragment the call was handed, which is
// what one table across them costs: a table sized for a single fragment
// would be a table per fragment, and the groups of each left to be folded
// into the groups of the rest.
//
// The sizing is guesswork, and separable from the table it sizes: a
// table found some other way — a key range counted up front, a
// partitioning that never fills — answers these questions differently
// without the loop that runs it changing.
//
// TODO(asuhan): guess from a count distinct sketch (for example
//               HyperLogLog) rather than from the rows alone.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_GROUPTABLE_H
#define MELD_EXECUTION_GROUPTABLE_H

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace mlir::meld {

/// The kind of table a plan that names none is given. A kind's name is
/// what both halves of it answer to: the code that fills a table in
/// (`Conversion/GroupTableKind.h`) and the storage it is filled into
/// (`Execution/GroupTableStorage.h`).
inline constexpr StringLiteral defaultGroupTableKind = "hash";

/// How a unit that groups reads its output buffers: the first
/// `keyColumns` of them hold a group's keys and the rest its measures,
/// and a row is a slot of the table rather than the next row. No keys is
/// a unit that does not group, and reads its buffers as rows.
struct GroupShape {
  int32_t keyColumns = 0;

  /// How far a probe may walk, or nothing to let it walk the whole table.
  int64_t probeLimit = 0;

  /// Which kind of table, which whoever runs the unit has to put where
  /// the unit will look for it. Has to outlive the launch.
  StringRef tableKind = defaultGroupTableKind;

  bool groups() const { return keyColumns != 0; }

  /// What that comes to in a table of `slots` slots.
  int64_t probeSlots(int64_t slots) const {
    return probeLimit > 0 ? std::min(probeLimit, slots) : slots;
  }
};

/// Where a grouped unit finds the description of its table among the
/// pointers that follow its output columns: a `MeldGroupTable`, which
/// says what the runtime needs to find a group in those buffers — where
/// each column is and how wide its values are, which slots are taken and
/// how many there are. The unit passes it back unread, because
/// everything done with it is done in the runtime.
inline constexpr int64_t groupTablePointerOffset = 0;

/// The most slots any table is given, which is the largest power of two
/// an int64 holds. Nothing is allocated anywhere near it; it is what a
/// table that cannot be outgrown comes to when nothing bounds it.
inline constexpr int64_t maxGroupTableSlots = int64_t{1} << 62;

/// `slots` rounded up to a power of two, and never nothing or more than
/// `maxGroupTableSlots`. A power of two, because the slot a hash lands
/// in is its low bits.
inline int64_t roundedGroupTableCapacity(int64_t slots) {
  return static_cast<int64_t>(
      std::bit_ceil(static_cast<uint64_t>(std::clamp<int64_t>(slots, 1, maxGroupTableSlots))));
}

/// The most slots a table over `numRows` rows is ever given: twice the
/// rows, rounded up.
///
/// A call meets no more groups than it has rows, so a table this size is
/// at most half full however distinct the keys turn out to be. The rows
/// are clamped first because they are a pairing's as well as a scan's,
/// and twice a number near the top of an int64 is not a number.
inline int64_t maxGroupTableCapacity(int64_t numRows) {
  return roundedGroupTableCapacity(std::clamp<int64_t>(numRows, 1, maxGroupTableSlots / 2) * 2);
}

/// The slots a table over `numRows` rows is given to start with: a tenth
/// of the rows, with a floor under it, and never more than the table that
/// cannot be outgrown.
///
/// Low on purpose: a slot is a row of the answer in every column, so
/// sizing for every row being its own group spends twice the input per
/// launch — on a card, memory the next query's columns would have been in.
inline int64_t initialGroupTableCapacity(int64_t numRows) {
  // Below this a table is not worth shrinking.
  constexpr int64_t smallestTable = 4096;

  return std::min(roundedGroupTableCapacity(std::max(numRows / 10, smallestTable)),
                  maxGroupTableCapacity(numRows));
}

/// The slots to try after a table of `slots` turned out too small: twice
/// as many, up to `mostSlots`, the table it cannot be grown past.
///
/// `mostSlots` is `maxGroupTableCapacity` of the rows where they are
/// known, and `maxGroupTableSlots` where they are not — a pairing can
/// make more rows than a count of them holds, and a bound that is not a
/// number bounds nothing.
inline int64_t nextGroupTableCapacity(int64_t slots, int64_t mostSlots) {
  // Doubled only where doubling stays under the ceiling, which also
  // keeps it a number: `mostSlots` is at most half of what an int64 has
  // room for, so twice anything below it is still one.
  if (slots >= mostSlots / 2)
    return mostSlots;
  return std::min(roundedGroupTableCapacity(slots * 2), mostSlots);
}

/// What `MeldGroupTable::probeLimit` is given for a table of `slots`
/// slots that cannot be grown past `mostSlots`. Far enough that linear
/// probing only walks it out on a table that is nearly full.
inline int64_t groupProbeLimit(int64_t slots, int64_t mostSlots) {
  constexpr int64_t probeSlots = 256;

  // Nowhere to retry to, so the walk runs to the end where a slot is free.
  if (slots >= mostSlots)
    return slots;
  return std::min<int64_t>(slots, probeSlots);
}

/// The table a grouped launch is given, and the tables it is given after
/// that one turns out too small. The whole of what the loop running those
/// launches knows about how big a table should be.
class GroupTableSizing {
public:
  /// The table a launch over `rows` rows starts with, which is never
  /// grown past `mostSlots`. `asked` is the size the run was told to
  /// use, or nothing to guess from the rows.
  GroupTableSizing(int64_t rows, int64_t mostSlots, int64_t asked = 0)
      : mostSlots_(mostSlots), slots_(std::min(asked > 0 ? roundedGroupTableCapacity(asked)
                                                         : initialGroupTableCapacity(rows),
                                               mostSlots)) {}

  int64_t slots() const { return slots_; }
  int64_t probeLimit() const { return groupProbeLimit(slots_, mostSlots_); }

  /// Grows to the next table to try, answering whether there was one.
  bool grow() {
    int64_t wider = nextGroupTableCapacity(slots_, mostSlots_);
    if (wider <= slots_)
      return false;
    slots_ = wider;
    return true;
  }

private:
  int64_t mostSlots_;
  int64_t slots_;
};

} // namespace mlir::meld

#endif // MELD_EXECUTION_GROUPTABLE_H
