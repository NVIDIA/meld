//===- ExecutionUnitABI.h - How compiled units are called -------*- C++ -*-===//
//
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

#include <cstdint>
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
/// An encoded column (COMPRESSION.md §6) keeps its pair, with an unused
/// values pointer. Its channels' buffers follow the last pair, in column
/// order, each in `codec::channelBuffersOf` order. Its fragments start at a
/// chunk boundary.
///
/// A string column's values are its 32-bit offsets, and two buffers of its
/// own follow the last pair the same way: its bytes, and its 64-bit offsets,
/// null where the offsets are 32-bit ones. A column whose bytes run past
/// where 32-bit offsets reach has 64-bit ones, and no values pointer; which
/// a fragment has is the fragment's to say, not the unit's.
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
/// Pointers may follow the columns in `outputs`, saying what the columns
/// alone cannot about how a unit is to read them. A unit that groups is
/// given one, and is given room for a table rather than for rows; see
/// `Execution/GroupTable.h`.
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
};

/// The type of a compiled execution unit, as the runtime calls it.
using ExecutionUnitFn = void (*)(int64_t start, int64_t stride, const int64_t *fragmentCounts,
                                 const void *literals, void **inputs, const int64_t *inputRows,
                                 const void *const *joins, void **outputs, int64_t *outputRows,
                                 int64_t outputCapacity, MeldStatus *status);

/// The name the lowering gives the function it generates for a root.
inline constexpr const char *executionUnitPrefix = "meld_unit_";

/// The name a Substrait function key is known by, with the signature it
/// was resolved for dropped: `sum` of `sum:fp64`.
inline std::string_view bareFunctionName(std::string_view key) {
  return key.substr(0, key.find(':'));
}

/// A measure is not always one column of a unit: almost every aggregate
/// is a single running total that folds into itself, but an average is
/// asked for as the sum and the count it is the quotient of, because
/// those are what fold. `Conversion/MeasureLayout.h` is where the two
/// ends agree on which columns a measure comes to.

} // namespace mlir::meld

#endif // MELD_EXECUTION_EXECUTIONUNITABI_H
