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
// themselves, read as a table of slots rather than as a list of rows. A
// slot is a row: a group's keys are the key columns of that row and its
// running totals the measure columns, so nothing has to be copied from
// one place to another, and a measure needs no separate flag saying
// whether it has seen a row, because its validity bit already says so.
// Whoever ran the unit finishes by moving the slots it used down to the
// front, and that is how many rows there were.
//
// That much every kind of table has in common, and is what is here.
// Finding a row's slot is particular to a kind, which writes it against
// `Conversion/GroupTableKind.h` and reaches a launch through
// `Execution/GroupTableStorage.h`, which is also where a kind says how
// big to make one.
//
// The rows are every row of every fragment the call was handed, which is
// what one table across them costs: a table sized for a single fragment
// would be a table per fragment, and the groups of each left to be folded
// into the groups of the rest.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_GROUPTABLE_H
#define MELD_EXECUTION_GROUPTABLE_H

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cstdint>

namespace mlir::meld {

/// Meld's own table, and what a plan that names none is given. A kind's
/// name is what both halves of it answer to: the code that fills a table
/// in (`Conversion/GroupTableKind.h`) and the storage it is filled into
/// (`Execution/GroupTableStorage.h`).
inline constexpr StringLiteral openAddressingGroupTableKind = "open-addressing";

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
  StringRef tableKind = openAddressingGroupTableKind;

  bool groups() const { return keyColumns != 0; }

  /// What that comes to in a table of `slots` slots.
  int64_t probeSlots(int64_t slots) const {
    return probeLimit > 0 ? std::min(probeLimit, slots) : slots;
  }
};

} // namespace mlir::meld

#endif // MELD_EXECUTION_GROUPTABLE_H
