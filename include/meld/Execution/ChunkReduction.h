//===- ChunkReduction.h - Folding what the chunks left behind ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The rest of an aggregate, after the chunks have run. A chunk sees only
// itself and leaves a row of running totals behind for every group it met,
// which is what keeps the chunks independent; the rows a group was left by
// different chunks are folded here into the one row the plan asked for.
//
// This is the same work however the chunks were run and however many there
// were, so it is here rather than beside either target: it is what makes
// the answer the same whichever way the input was chunked.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_CHUNKREDUCTION_H
#define MELD_EXECUTION_CHUNKREDUCTION_H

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

  /// How many of the columns a chunk is written in are grouping keys.
  /// The measures are the columns after them. What the root answers with
  /// may be a choice among the two, which is made after this.
  unsigned keys = 0;

  /// How the running totals the chunks leave behind combine, one per
  /// measure, in the order the measure columns appear.
  SmallVector<AggregateKind> measures;

  bool groups() const { return keys != 0; }
};

/// Folds the rows the chunks left behind into the one row each group is
/// owed, which is what makes the answer the same however the input was
/// chunked. No rows at all is still an answer when there is nothing to
/// group by, and this is where it comes from: a total of nothing is NULL,
/// a count of nothing is zero.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
combinePartials(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials,
                const Aggregation &aggregation, const std::shared_ptr<arrow::Schema> &schema);

} // namespace mlir::meld

#endif // MELD_EXECUTION_CHUNKREDUCTION_H
