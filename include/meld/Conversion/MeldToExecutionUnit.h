//===- MeldToExecutionUnit.h - Plans to callable code -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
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

/// Replaces each `meld.root` with the function that computes it: one loop
/// over the rows of the root's scan, with its filters and projections fused
/// into the body. See `meld/Execution/ExecutionUnitABI.h` for how the
/// function is called.
///
/// `dictionaries` is what the plan's domains are resolved against, and has
/// to outlive the pass. A plan with no dictionary-encoded literal needs
/// none, which is why it may be null.
///
std::unique_ptr<Pass>
createConvertMeldToExecutionUnitPass(UnitTarget target = UnitTarget::Cpu,
                                     const DictionaryMap *dictionaries = nullptr,
                                     GroupTableChooser chooseGroupTable = {});

} // namespace meld
} // namespace mlir

#endif // MELD_CONVERSION_MELDTOEXECUTIONUNIT_H
