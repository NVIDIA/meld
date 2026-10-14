//===- ExecutionUnitABI.h - How compiled units are called -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The contract between the code Meld generates and the runtime that calls
// it. Both the lowering and the runtime include this, so that neither can
// change the shape of a call without the other noticing.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_EXECUTIONUNITABI_H
#define MELD_EXECUTION_EXECUTIONUNITABI_H

#include "meld/Runtime/Status.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <string_view>

namespace mlir::meld {

/// An execution unit is one compiled function, fusing everything between two
/// points where rows have to be written out. It is called as
///
///     void unit(int64_t start, int64_t stride, const int64_t *fragmentCounts,
///               const void *literals,
///               void **inputs, const int64_t *inputRows, const void *const *joins,
///               void **outputs, int64_t *outputRows, int64_t outputCapacity,
///               MeldStatus *status);
///
/// and runs, in every one of the fragments of its first input, the rows
/// `start`, `start + stride`, ... below that fragment's row count.
///
/// `start` and `stride` are what make one body serve both targets: a CPU
/// thread passes its own index and the number of threads, a GPU lane passes
/// the thread index and the grid stride. Meld generates the loop once.
///
/// `literals` holds the values the plan was written with, which a unit
/// loads rather than carries; it is null for a unit that reads none. See
/// `Execution/LiteralBuffer.h`.
///
/// A fragment is one record batch of an input table, and a unit is handed
/// several because a table is rarely one: it may be backed by a file
/// apiece, or fragmented to be read. They go over together so that a
/// call is not per batch — on a GPU that would be a kernel launch, a set of
/// buffers and a row of running totals for each — and they share the output
/// buffers and the group table of the call that reads them.
///
/// `inputs` has one pointer per fragment, and each points at that
/// fragment's own columns. Those, and `outputs`, are flat arrays of
/// pointers, two per column, in the order the columns appear:
///
///   - `[2 * i]` is the column's values buffer, laid out as Arrow lays it
///     out: one element per row, except a boolean column, which is a bitmap;
///   - `[2 * i + 1]` is the column's validity bitmap, or null when the
///     column's type admits no NULL.
///
/// `inputRows` has one row count per fragment, in the same order, because
/// nothing about a fragment's buffers says how far they run.
///
/// `fragmentCounts` says how many fragments each input was given,
/// in the order `scansOf` counts the scans, and `inputs` and `inputRows`
/// hold those fragments one input after another in that same order.
/// Only the first input can be fragmented, for now.
///
/// `joins` has one `MeldJoinTable` per join the unit pairs by key, in the
/// order `equiJoinsOf` counts them, and is null for a unit with none.
///
/// Arrow's array offset is not part of this: the runtime hands over buffers
/// that start at row zero, copying the rare sliced array rather than making
/// every generated load pay for one.
///
/// A unit writes its rows from index zero of each output buffer and stores
/// how many it wrote through `outputRows`. The buffers arrive zeroed, so
/// that a bitmap only ever has bits set into it.
///
/// `outputCapacity` is how many rows those buffers hold, and a unit writes
/// no row past it. It counts every row it would have written regardless, so
/// a retry can use the correct capacity.
///
/// A unit that groups is given room for a hash table instead, which is
/// what `initialGroupTableCapacity` below is about.
///
/// `status` arrives at `meldStatusOk` and is how a unit reports; see
/// `Runtime/Status.h`.
struct ExecutionUnitABI {
  /// The number of pointers a column contributes to a fragment's columns
  /// or to `outputs`.
  static constexpr int64_t pointersPerColumn = 2;

  /// The offset of a column's values buffer within those pointers.
  static constexpr int64_t valuesPointerOffset = 0;

  /// The offset of a column's validity bitmap within those pointers.
  static constexpr int64_t validityPointerOffset = 1;

  /// Where a grouped unit finds the description of its table in `outputs`,
  /// counted from the end of the columns.
  static constexpr int64_t groupTablePointerOffset = 0;
};

/// The room a grouped unit's output buffers are given over the `numRows`
/// rows it is handed, which the functions below work out between them.
///
/// A grouped aggregation has to keep one running total per group, and it
/// keeps them where those totals are going anyway — in the output buffers
/// themselves, read as a hash table rather than as a list of rows. A slot
/// is a row: a group's keys are the key columns of that row and its
/// running totals the measure columns, so nothing has to be copied from
/// one place to another, and a measure needs no separate flag saying
/// whether it has seen a row, because its validity bit already says so.
/// Whoever ran the unit finishes by moving the slots it used down to the
/// front, and that is how many rows there were.
///
/// One pointer follows the columns in `outputs`: a `MeldGroupTable`, which
/// says what the runtime needs to know to find a group in those buffers —
/// where each column is and how wide its values are, which slots are taken
/// and how many there are. The unit passes it back unread, because
/// everything done with it is done in the runtime.
///
/// The rows are every row of every fragment the call was handed, which is
/// what one table across them costs: a table sized for a single fragment
/// would be a table per fragment, and the groups of each left to be
/// folded into the groups of the rest.
///
/// TODO(asuhan): guess from a count distinct sketch (for example
///               HyperLogLog) rather than from the rows alone.

/// The most slots any table is given, which is the largest power of two
/// an int64 holds. Nothing is allocated anywhere near it; it is what a
/// table that cannot be outgrown comes to when nothing bounds it.
inline constexpr int64_t maxGroupTableSlots = int64_t{1} << 62;

/// `slots` rounded up to a power of two, and never nothing or more than
/// `mostGroupTableSlots`. A power of two, because the slot a hash lands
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
/// known, and `mostGroupTableSlots` where they are not — a pairing can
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

/// How a unit that groups reads its output buffers: the first
/// `keyColumns` of them hold a group's keys and the rest its measures,
/// and a row is a slot of a hash table rather than the next row. No keys
/// is a unit that does not group, and reads its buffers as rows.
struct GroupShape {
  int32_t keyColumns = 0;

  /// How far a probe may walk, or nothing to let it walk the whole table.
  int64_t probeLimit = 0;

  bool groups() const { return keyColumns != 0; }

  /// What that comes to in a table of `slots` slots.
  int64_t probeSlots(int64_t slots) const {
    return probeLimit > 0 ? std::min(probeLimit, slots) : slots;
  }
};

/// The type of a compiled execution unit, as the runtime calls it.
using ExecutionUnitFn = void (*)(int64_t start, int64_t stride, const int64_t *fragmentCounts,
                                 const void *literals, void **inputs, const int64_t *inputRows,
                                 const void *const *joins, void **outputs, int64_t *outputRows,
                                 int64_t outputCapacity, MeldStatus *status);

/// The name the lowering gives the function it generates for a root.
inline constexpr const char *executionUnitPrefix = "meld_unit_";

/// The aggregate functions a unit knows how to accumulate.
///
/// A call sees only the fragments it was handed, so an aggregating one can
/// only leave one row of running totals behind, which is what keeps the
/// calls independent of each other. The runtime folds those rows into the
/// one row the plan asked for, so both ends have to read a measure the
/// same way; this is where they agree on it.
enum class AggregateKind { Sum, Count, Min, Max };

/// The name a Substrait function key is known by, with the signature it
/// was resolved for dropped: `sum` of `sum:fp64`.
inline std::string_view bareFunctionName(std::string_view key) {
  return key.substr(0, key.find(':'));
}

/// The kind the Substrait function key `name` asks for, `sum:fp64` being a
/// sum, or nothing when it is not one of these.
inline std::optional<AggregateKind> aggregateKindOf(std::string_view name) {
  std::string_view bare = bareFunctionName(name);
  if (bare == "sum")
    return AggregateKind::Sum;
  if (bare == "count")
    return AggregateKind::Count;
  if (bare == "min")
    return AggregateKind::Min;
  if (bare == "max")
    return AggregateKind::Max;
  return std::nullopt;
}

/// What a unit keeps for one of a plan's measures, which is not always the
/// measure the plan asked for.
///
/// Almost every aggregate is a single running total that folds into
/// itself: a sum of sums is a sum, a least of leasts is the least, so a
/// call can answer for the rows it was handed and the calls can be folded
/// afterwards. An average is the one that cannot — the average of two
/// calls' averages is not the average of their rows, in whatever order
/// they are folded — so a unit is asked for the two totals an average is
/// the quotient of instead: the sum of the values, and the count of them
/// in a 64-bit column written directly after it.
///
/// The sum does not go in the column the average would have answered
/// from, because it does not fit there: values near the top of their type
/// add up past it long before their average leaves it. It goes in a
/// column of the wider type `averageSumType` gives, and the quotient
/// narrows back to the answer's own. That is the whole of the layout both
/// ends have to agree on, and both ends ask that one function for it.
///
/// Neither the unit nor the folding knows that pair was ever an average.
/// The sum folds as a sum and the count as a count, which is the whole of
/// why the calls still combine, and the division waits until both are
/// final — one pass over the groups where the answer is assembled, rather
/// than anything a row pays for.
struct MeasureFold {
  /// How the column the measure answers from folds. An average answers
  /// from the sum of its values.
  AggregateKind kind;

  /// Whether a count of those same values follows that column, which is
  /// what makes the two of them an average.
  bool averages = false;
};

/// The fold the Substrait function key `name` asks a unit for, `avg:fp64`
/// being an average, or nothing when it is not one Meld folds.
///
/// Both the lowering and the runtime ask here. A unit that writes a column
/// the plan never asked for is only sound if both ends lay its columns out
/// the same way, so this is where they agree that an average is a sum
/// followed by a count.
inline std::optional<MeasureFold> measureFoldOf(std::string_view name) {
  // The count an average keeps is of the values it averages and not of the
  // rows it saw, so it counts exactly the rows the sum adds.
  if (bareFunctionName(name) == "avg")
    return MeasureFold{AggregateKind::Sum, /*averages=*/true};
  if (std::optional<AggregateKind> kind = aggregateKindOf(name))
    return MeasureFold{*kind};
  return std::nullopt;
}

} // namespace mlir::meld

#endif // MELD_EXECUTION_EXECUTIONUNITABI_H
