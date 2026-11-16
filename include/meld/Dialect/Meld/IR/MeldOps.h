//===- MeldOps.h - Operations in the meld dialect ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDOPS_H
#define MELD_DIALECT_MELD_IR_MELDOPS_H

#include "meld/Dialect/Meld/IR/MeldAttrs.h"
#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Dialect/Meld/IR/MeldTypes.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "meld/Dialect/Meld/IR/MeldOps.h.inc"

namespace mlir::meld {

/// A root's answer read as an aggregation and a choice among its columns.
///
/// A projection above an aggregation is not a stage rows pass through:
/// the rows have been counted by the time it runs, and what it reads are
/// the keys and the measures. Where all it does with them is say which of
/// them the answer's columns are, and in what order, it decides where a
/// column goes and never what is in one — so it is work no backend has to
/// do, and this is how one asks.
struct AggregateAnswer {
  /// The aggregation the root ends in, or null when it ends in anything
  /// else — including a projection above an aggregation that computes a
  /// field rather than choosing one.
  AggregateOp aggregateOp;

  /// Which column of the aggregation each column of the answer is. Empty
  /// when the answer is the aggregation's columns as they stand, which is
  /// a root with nothing between the two.
  SmallVector<unsigned> columns;
};

/// Reads `rootOp`'s answer that way. Only meaningful on a verified
/// operation.
AggregateAnswer aggregateAnswerOf(RootOp rootOp);

/// The ordering a root ends in: what puts its rows in order, and what
/// takes a window of them.
///
/// Sorting is a pipeline breaker. A unit streams one row at a time through
/// filters and projections and never holds two at once, which is the whole
/// of what putting rows in order needs, so a `meld.sort` is not a stage of
/// one. Neither is a `meld.fetch` above a sort: which rows the first ones
/// are is not settled until the last of them has been ordered. Both are
/// work over the rows a unit has already written, done once every call of
/// it is in, and this is how a backend tells them from the pipeline below.
struct RootOrdering {
  /// The `meld.sort` and `meld.fetch` operations the root ends in,
  /// bottom-most first, which is the order they are applied in. Empty when
  /// the root orders nothing.
  SmallVector<Operation *> stages;

  /// The relation they order, and so the one the root's pipeline computes.
  /// It is what the root yields when there is no ordering above it.
  Value rows;
};

/// Reads `rootOp`'s ordering that way. Only meaningful on a verified
/// operation.
RootOrdering rootOrderingOf(RootOp rootOp);

/// The tables `rootOp` reads, leftmost scan first.
SmallVector<NamedTableOp> scansOf(RootOp rootOp);

/// The tables `relation` is computed from, leftmost scan first.
SmallVector<NamedTableOp> scansOf(Value relation);

/// A join a backend may answer by hash rather than loops: a `meld.filter`
/// whose condition requires keys of one side of a `meld.cross_join` below
/// it to equal keys of the other, or a `meld.join` whose condition does.
///
/// The hash table can return false positives, so the condition is still
/// evaluated.
struct EquiJoin {
  /// The filter or the `meld.join`, which identifies the join.
  Operation *joinOp;
  /// The side that probes, which is the left.
  Value probeSide;
  /// Over the left's fields followed by the right's.
  Region *condition;
  /// The scan on the right, which is the side a table is built over.
  NamedTableOp buildScan;
  /// Which fields of the left side are equated with which columns of
  /// `buildScan`, in the order the keys are handed over.
  SmallVector<unsigned> probeFields;
  SmallVector<unsigned> buildColumns;
  /// Which of the keys are of `is_not_distinct_from`, which pairs a NULL
  /// with a NULL, one bit each, low bit first.
  uint64_t nullSafeKeys = 0;
};

/// Reads every join of `rootOp`, outermost first and left to right.
SmallVector<EquiJoin> equiJoinsOf(RootOp rootOp);

/// The column a grouping key reads, where it reads one.
///
/// What is true of a column is true of a key that is that column and of
/// nothing else: that its values run from one bound to another, that it
/// is dense, that it is already in order. A backend with a use for such a
/// fact has to know which column it is being told about, and a key is an
/// expression, so for most keys the answer is that there is no column.
struct GroupKeyColumn {
  /// The table's name, in the parts the plan gave it, and the column's
  /// among the ones that table is read for. Both null where the key
  /// computes rather than reads.
  ArrayAttr table;
  StringAttr column;

  explicit operator bool() const { return static_cast<bool>(column); }
};

/// One per key of `aggregateOp`, in the order it yields them. Only
/// meaningful on a verified operation.
SmallVector<GroupKeyColumn> groupKeyColumnsOf(AggregateOp aggregateOp);

/// The domain the string constant `value` turns out to be a string of:
/// inherits it from `!meld.dict_string` which is compared against.
llvm::StringRef domainOfStringConstant(Value value);

} // namespace mlir::meld

#endif // MELD_DIALECT_MELD_IR_MELDOPS_H
