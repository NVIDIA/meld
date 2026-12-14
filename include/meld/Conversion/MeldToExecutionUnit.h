//===- MeldToExecutionUnit.h - Plans to callable code -----------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CONVERSION_MELDTOEXECUTIONUNIT_H
#define MELD_CONVERSION_MELDTOEXECUTIONUNIT_H

#include "meld/Execution/Dictionary.h"
#include "meld/Execution/GroupTable.h"

#include <functional>
#include <memory>

namespace mlir {
class Pass;

namespace meld {

class AggregateOp;

/// The kind of table to emit a group-by with. Empty is
/// `openAddressingGroupTableKind` for every group-by.
using GroupTableChooser = std::function<StringRef(AggregateOp)>;

GroupTableChooser alwaysGroupTable(StringRef kind);

/// What kind of machine a unit is being compiled for. The loop body is the
/// same for both; what differs is where a thread's first row and its stride
/// come from, and how a thread claims the output row it writes.
enum class UnitTarget {
  /// One thread owns the output, and the loop carries where the next row
  /// goes.
  Cpu,

  /// Many lanes share the output, and a lane claims a row by bumping the
  /// count of them. Rows come out in no particular order.
  Gpu,
};

/// How a GPU thread that runs a unit finds out which rows to process.
///
/// Each GPU thread processes the rows `first`, `first + stride`,
/// `first + 2 * stride` and so on. The unit gets `first` and `stride` by
/// calling a helper function, `meld_thread_rows`. This setting chooses who
/// provides that function.
enum class UnitLanes {
  /// Meld generates `meld_thread_rows`. The generated function uses the
  /// thread's index among all the threads of the kernel and the kernel's
  /// total thread count. This is correct when the unit is launched as its
  /// own kernel, which is how Meld runs a unit.
  Grid,

  /// Meld does not generate `meld_thread_rows`. The program that links the
  /// unit has to provide it. Use this when the unit is called as a function
  /// from inside another kernel and only some of that kernel's threads run
  /// the unit, because the kernel's thread index and thread count would
  /// then give the wrong rows. `compileToPtx` compiles such a unit as a
  /// function and not as a kernel.
  External,
};

/// How the lanes of a GPU unit fold rows into the groups of a grouped
/// aggregation. Only a GPU unit asks: a CPU thread folds alone.
enum class GroupFolds {
  /// Every lane folds each of its rows into its group's slot with its own
  /// atomics.
  Lane,

  /// The lanes of a warp that are folding into the same slot at once add
  /// up what they bring among themselves first, and one of them folds the
  /// total. Few groups mean many lanes on one slot, which this saves the
  /// atomics of; many mean a lane alone on its slot, which costs a vote.
  Warp,
};

/// Replaces each `meld.root` with the function that computes it: one loop
/// over the rows of the root's scan, with its filters and projections fused
/// into the body. See `meld/Execution/ExecutionUnitABI.h` for how the
/// function is called.
///
/// `dictionaries` is what the plan's domains are resolved against, and has
/// to outlive the pass. A plan with no dictionary-encoded literal needs
/// none, which is why it may be null.
///
/// `lanes` is only used for a GPU unit. A CPU unit does not call
/// `meld_thread_rows`: its caller makes one call per thread and passes that
/// thread's `first` and `stride` as the `start` and `stride` arguments.
std::unique_ptr<Pass> createConvertMeldToExecutionUnitPass(
    UnitTarget target = UnitTarget::Cpu, const DictionaryMap *dictionaries = nullptr,
    GroupTableChooser chooseGroupTable = {}, UnitLanes lanes = UnitLanes::Grid,
    GroupFolds groupFolds = GroupFolds::Warp);

} // namespace meld
} // namespace mlir

#endif // MELD_CONVERSION_MELDTOEXECUTIONUNIT_H
