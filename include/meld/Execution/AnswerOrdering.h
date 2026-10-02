//===- AnswerOrdering.h - Putting a root's answer in order ------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The rest of a root, after its rows have been worked out: the order they
// are put in, and the window of them it answers with.
//
// A sort is a pipeline breaker, and the reason is the unit itself. A unit
// streams one row at a time and never holds two at once, which is the whole
// of what comparing rows needs; worse, its chunks are independent, and no
// chunk can say where its rows go among another's. So ordering waits until
// every chunk is in and the answer's columns stand assembled, and is a pass
// over those columns rather than over the rows.
//
// That is also what makes it cheap to say and cheap to do: ordering columns
// that are already there is one engineered primitive, and the one here is
// Arrow's. DESIGN.md §7.5 is explicit that a sort is called and not
// synthesized.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_ANSWERORDERING_H
#define MELD_EXECUTION_ANSWERORDERING_H

#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace mlir::meld {

/// One key an ordering compares rows by: a column of the answer, and the
/// way that column is compared.
struct SortKey {
  /// The column of the answer the key is. A key worked out from the
  /// columns is not one of them, and is not an ordering a backend is
  /// handed — see `SortOp::getKeyFields`.
  unsigned column;

  SortDirection direction;
};

/// One stage of an ordering: the rows put in an order, and a window of
/// them taken.
///
/// A `meld.sort` is a stage that orders and keeps every row, and a
/// `meld.fetch` one that orders by nothing and keeps a window, which is
/// what lets the two be written as one thing and applied in the order the
/// plan nests them. Which rows a window holds is the order they are in,
/// so the two are not interchangeable and are not collapsed into one
/// stage.
struct OrderingStage {
  /// The keys the rows are ordered by, outermost first, or none when the
  /// stage only takes a window of the order they arrived in.
  SmallVector<SortKey> keys;

  /// The rows the stage keeps: how many to skip, and how many to take
  /// after those. A count of `allRows` keeps every row left.
  int64_t offset = 0;
  int64_t count = FetchOp::allRows;

  bool orders() const { return !keys.empty(); }
  bool takesEveryRow() const { return offset == 0 && count == FetchOp::allRows; }
};

/// A root's ordering as the runtime holds it, bottom-most stage first.
/// Read off the plan before it is compiled, because compiling replaces a
/// plan with the code that runs it.
using Ordering = std::vector<OrderingStage>;

/// `stages`, which are the `meld.sort` and `meld.fetch` operations
/// `rootOrderingOf` reported, read that way. Fails on a sort whose keys
/// are not columns of what it orders: the rows those would be worked out
/// from have been written and streamed past by the time a sort runs, and a
/// plan that wants such a key puts the `meld.project` computing it below
/// the sort.
FailureOr<Ordering> orderingOf(ArrayRef<Operation *> stages);

/// `table` with `ordering` applied: its stages in turn, each putting the
/// rows in an order and taking a window of them.
///
/// The order is total up to rows no key tells apart, which keep the order
/// they arrived in. That is more than SQL promises, and it is what makes
/// an answer the same however the input was chunked — provided the rows
/// arrived in the same order, which is the CPU target's chunks in order
/// and is nothing at all on a GPU, where the lanes claim output rows as
/// they finish.
arrow::Result<std::shared_ptr<arrow::Table>> applyOrdering(std::shared_ptr<arrow::Table> table,
                                                           const Ordering &ordering);

} // namespace mlir::meld

#endif // MELD_EXECUTION_ANSWERORDERING_H
