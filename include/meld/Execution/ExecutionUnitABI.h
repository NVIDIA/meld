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

#include <cstdint>
#include <optional>
#include <string_view>

namespace mlir::meld {

/// An execution unit is one compiled function, fusing everything between two
/// points where rows have to be written out. It is called as
///
///     void unit(int64_t start, int64_t stride, int64_t numRows,
///               void **inputs, void **outputs, int64_t *outputRows);
///
/// and runs the rows `start`, `start + stride`, ... below `numRows`.
///
/// `start` and `stride` are what make one body serve both targets: a CPU
/// thread passes its own index and the number of threads, a GPU lane passes
/// the thread index and the grid stride. Meld generates the loop once.
///
/// `inputs` and `outputs` are flat arrays of pointers, two per column, in
/// the order the columns appear:
///
///   - `[2 * i]` is the column's values buffer, laid out as Arrow lays it
///     out: one element per row, except a boolean column, which is a bitmap;
///   - `[2 * i + 1]` is the column's validity bitmap, or null when the
///     column's type admits no NULL.
///
/// Arrow's array offset is not part of this: the runtime hands over buffers
/// that start at row zero, copying the rare sliced array rather than making
/// every generated load pay for one.
///
/// A unit writes its rows from index zero of each output buffer and stores
/// how many it wrote through `outputRows`. Output buffers hold room for
/// `numRows` rows, which is what a unit produces when nothing filters, and
/// they arrive zeroed so that a bitmap only ever has bits set into it.
struct ExecutionUnitABI {
  /// The number of pointers a column contributes to `inputs` or `outputs`.
  static constexpr int64_t pointersPerColumn = 2;

  /// The offset of a column's values buffer within those pointers.
  static constexpr int64_t valuesPointerOffset = 0;

  /// The offset of a column's validity bitmap within those pointers.
  static constexpr int64_t validityPointerOffset = 1;

  /// Where a grouped unit finds the description of its table in `outputs`,
  /// counted from the end of the columns.
  static constexpr int64_t groupTablePointerOffset = 0;
};

/// The type of a compiled execution unit, as the runtime calls it.
using ExecutionUnitFn = void (*)(int64_t start, int64_t stride, int64_t numRows, void **inputs,
                                 void **outputs, int64_t *outputRows);

/// The name the lowering gives the function it generates for a root.
inline constexpr const char *executionUnitPrefix = "meld_unit_";

/// The aggregate functions a unit knows how to accumulate.
///
/// A unit sees one chunk, so an aggregating one can only leave one row of
/// running totals behind, which is what keeps the chunks independent. The
/// runtime folds those rows into the one row the plan asked for, so both
/// ends have to read a measure the same way; this is where they agree on it.
enum class AggregateKind { Sum, Count, Min, Max };

/// The kind the Substrait function key `name` asks for, `sum:fp64` being a
/// sum, or nothing when it is not one of these.
inline std::optional<AggregateKind> aggregateKindOf(std::string_view name) {
  std::string_view bare = name.substr(0, name.find(':'));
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

} // namespace mlir::meld

#endif // MELD_EXECUTION_EXECUTIONUNITABI_H
