//===- ChunkReduction.h - Folding what the chunks left behind ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The rest of an aggregate, after the units have run. A call of a unit
// sees only the fragments it was handed and leaves a row of running totals
// behind for every group it met, which is what keeps the calls
// independent; the rows a group was left by different calls are folded
// here into the one row the plan asked for.
//
// How much there is to fold is how many calls there were, and a unit being
// handed every fragment of a table at once is what makes that few: a
// single launch over the whole of a table leaves one row per group and
// nothing to fold it with. What is left here is what the calls cannot
// avoid — a thread apiece on the CPU, a card apiece on a machine with
// several, a lane apiece where the aggregation does not group.
//
// It is also where an average becomes one: a unit is asked for the sum and
// the count instead, because those are what fold, and the division waits
// until the folding is done with them.
//
// This is the same work however the calls were run and however many there
// were, so it is here rather than beside either target: it is what makes
// the answer the same whichever way the input was split.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_CHUNKREDUCTION_H
#define MELD_EXECUTION_CHUNKREDUCTION_H

#include "meld/Execution/AggregateCombine.h"
#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <memory>

namespace mlir::meld {

/// The aggregation a root ends in, empty value when it's a non-aggregating root.
struct Aggregation {
  bool aggregates = false;

  /// How many of the columns a call is written in are grouping keys.
  /// The measures are the columns after them. What the root answers with
  /// may be a choice among the two, which is made after this.
  unsigned keys = 0;

  /// How the running totals the calls leave behind combine, one per
  /// measure, in the order the measure columns appear.
  SmallVector<const AggregateCombine *> measures;

  bool groups() const { return keys != 0; }
};

/// Folds the rows the calls left behind into the one row each group is
/// owed, which is what makes the answer the same however the input was
/// split. No rows at all is still an answer when there is nothing to
/// group by, and this is where it comes from: a total of nothing is NULL,
/// a count of nothing is zero.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
combinePartials(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials,
                const Aggregation &aggregation, const std::shared_ptr<arrow::Schema> &schema);

/// The average that the totals in `sums` and the counts in `counts` are
/// of, one row at a time, as `field` holds it.
///
/// This is all that is left of an average once the calls are folded. An
/// average does not fold into itself, so a unit was asked for the sum and
/// the count instead, which do; the quotient is theirs to take, and it is
/// taken once — a pass over the groups rather than over the rows.
///
/// A group that counted no values has no average, and says so the way its
/// total already does: with a NULL. Its count is turned into one first, so
/// that the division is asked to skip the row rather than to answer it —
/// nothing divided by no values is no average of them, and an integer
/// divided by zero is not a value a machine hands back at all.
///
/// So the answer admits NULL wherever a group might count nothing, which
/// is any group at all, and an average is refused a column that does not.
arrow::Result<std::shared_ptr<arrow::Array>>
averageOf(const arrow::Array &sums, const arrow::Array &counts, const arrow::Field &field);

} // namespace mlir::meld

#endif // MELD_EXECUTION_CHUNKREDUCTION_H
