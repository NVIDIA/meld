//===- AggregateEmitter.h - What rows add up to -----------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What a plan's measures come to over the rows that reach them: the running
// value each one keeps, how a row folds into it, and what it answers once
// the last row has been through. Nothing here says where those running
// values live, which is the one thing that tells an aggregation that groups
// from one that does not: the loop carries them when it groups by nothing,
// and a table holds them when it groups.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_LIB_CONVERSION_AGGREGATEEMITTER_H
#define MELD_LIB_CONVERSION_AGGREGATEEMITTER_H

#include "EmitContext.h"
#include "RowExpressionEmitter.h"
#include "meld/Conversion/AggregateFold.h"

#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir::meld {

/// What an aggregate function keeps between rows.
///
/// Every one of these is a running value and, for those that can see no
/// rows at all, a flag saying whether it has seen one. SUM of nothing is
/// NULL rather than zero, and the flag is how that is told apart from a sum
/// that happens to be zero. COUNT of nothing is zero, so it carries no flag.
struct Accumulator {
  /// What the running value does with a row.
  const AggregateFold *fold = nullptr;
  /// The type the running value is held in, which is the measure's own
  /// result type: Substrait's `sum:fp64` answers in fp64. An average is
  /// the exception, holding its sum in the wider type the sum needs.
  Type payload;
  /// Whether the measure is over a value at all. `count()` is not, and
  /// counts rows.
  bool hasArgument = true;
  /// What the measure is called and where in the plan it stands: the name
  /// the code folding it takes, and where the chain under that name leads.
  std::string name;
  LocationAttr source;
  /// Which of the aggregation's measures this is a column of, and which
  /// part of it where it answers in more than one: `sum` and `count` for an
  /// average, and nothing for a measure that is one column.
  unsigned measure = 0;
  StringRef part;

  bool foldsValue() const { return fold->foldsValue(); }
  bool tracksSeen() const { return fold->tracksSeen(); }
};

/// Emits the folds a plan's measures ask for, and holds what it reads of
/// the aggregation it was handed.
class AggregateEmitter {
public:
  AggregateEmitter(EmitContext &context, RowExpressionEmitter &expressions)
      : context_(context), expressions_(expressions), builder_(context.builder()),
        loc_(context.loc()) {}

  /// Reads the keys and measures of `aggregateOp` and how they accumulate.
  /// Everything below answers about that one operation, so this comes
  /// first.
  LogicalResult collectAccumulators(AggregateOp aggregateOp);

  /// One per column of running totals the unit leaves behind, in the order
  /// it writes them, which is a column per measure except for an average:
  /// that is a sum and the count it is to be divided by, and the division
  /// is none of the unit's business. The keys come first in the output, so
  /// the column an accumulator writes is `groupKeys()` past its index
  /// here.
  ArrayRef<Accumulator> accumulators() const { return accumulators_; }

  /// The types of the columns the unit writes: the aggregation's keys, and
  /// then one per accumulator. These are the aggregation's own field types
  /// wherever a measure is one column it answers in, which is every
  /// measure but an average.
  ArrayRef<Type> unitFieldTypes() const { return unitFieldTypes_; }

  /// Whether the aggregation groups, which is what puts a hash table in
  /// the output buffers instead of running totals in the loop.
  bool grouped() const { return groupKeys_ != 0; }

  /// How many of the output columns are grouping keys, which is none when
  /// the aggregation groups by nothing. The measures are the columns after
  /// them.
  unsigned groupKeys() const { return groupKeys_; }

  /// The state the loop starts with, before any row has been folded in.
  SmallVector<Value> initialAccumulators();

  /// Folds one row's measure arguments into the running state.
  FailureOr<SmallVector<Value>> updateAccumulators(ArrayRef<FieldValue> row, ValueRange carried);

  /// What an accumulator answers once every row has been through it.
  FieldValue finishAccumulator(const Accumulator &accumulator, ValueRange state);

  /// The four below are the folds themselves rather than the loop around
  /// them, which is what a grouped aggregation reaches for: it keeps its
  /// running values in a table and so runs no loop of its own, but folds
  /// exactly as this one does.

  /// Evaluates the measures region over `row` and returns what each
  /// column is to accumulate, in the order of `accumulators()`. A measure
  /// over nothing at all, which is `count()`, has no value here, and an
  /// average's two columns accumulate the one value twice.
  FailureOr<SmallVector<FieldValue>> measureArguments(ArrayRef<FieldValue> row);

  /// One accumulator's state after `value`, which is skipped when NULL.
  SmallVector<Value> foldAccumulator(const Accumulator &accumulator, ValueRange state,
                                     FieldValue value);

  /// What an aggregate answers over no rows at all, as a value rather than
  /// as the absence of one: zero for a sum or a count, and for a least or
  /// a greatest the far end of the type, which any value it meets beats.
  Value identityOf(const Accumulator &accumulator);

  /// Whether a row is one this measure counts, which every row is except a
  /// NULL where a value was wanted.
  Value measureCounts(const Accumulator &accumulator, FieldValue value);

  /// Whether the measure has an answer for its group once `value` is in.
  ///
  /// A grouped measure keeps whether its group has seen a value in the
  /// column's validity bit, and this is what a row writes there. For most
  /// measures that is whether the row counted — a group every row of which
  /// was NULL has no sum, no least and no greatest. A count has an answer
  /// from the start, zero, so every row writes that it has one, including
  /// a row the count does not count.
  Value measureHasAnswer(const Accumulator &accumulator, FieldValue value);

private:
  func::FuncOp foldAccumulatorFunc(const Accumulator &accumulator);

  /// Adds one column of running totals: what it folds, the type it is
  /// written in, and the value it folds as that value stands in the
  /// measures region — null for a count of rows, which is over nothing at
  /// all.
  void addColumn(const Accumulator &accumulator, Type fieldType, Value argument);

  /// `value` in the type its column folds in, which is wider than the
  /// value's own only where an average is adding up values that would
  /// overflow the type it answers in.
  FieldValue widenToColumn(const Accumulator &accumulator, FieldValue value);

  EmitContext &context_;
  RowExpressionEmitter &expressions_;
  OpBuilder &builder_;
  Location &loc_;

  /// The operation the accumulators were read from. The measures are
  /// evaluated out of it again at every row.
  AggregateOp aggregateOp_;
  SmallVector<Accumulator> accumulators_;
  SmallVector<Type> unitFieldTypes_;

  /// The value each column folds, as it stands in the measures region.
  /// One per accumulator: two columns name the same value where the
  /// measure is an average, and a count of rows names none.
  SmallVector<Value> columnArguments_;

  unsigned groupKeys_ = 0;
};

} // namespace mlir::meld

#endif // MELD_LIB_CONVERSION_AGGREGATEEMITTER_H
