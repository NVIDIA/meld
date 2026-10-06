//===- GroupEmitter.h - Rows into the groups they belong to -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Where a grouped aggregation keeps its running values: a hash table in the
// output buffers, one slot to a group. Finding a row's slot is a question
// about memory that no plan changes, so the runtime answers it and the unit
// only says what the row's keys came to. Folding into the slot is
// arithmetic on a typed value, so that stays here.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_LIB_CONVERSION_GROUPEMITTER_H
#define MELD_LIB_CONVERSION_GROUPEMITTER_H

#include "AggregateEmitter.h"
#include "ColumnAccess.h"
#include "EmitContext.h"
#include "RowExpressionEmitter.h"

#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir::meld {

/// Accumulates rows into a table of groups built in the output buffers.
class GroupEmitter {
public:
  GroupEmitter(EmitContext &context, ColumnAccess &columns, RowExpressionEmitter &expressions,
               AggregateEmitter &aggregates)
      : context_(context), columns_(columns), expressions_(expressions), aggregates_(aggregates),
        builder_(context.builder()), loc_(context.loc()) {}

  /// Reads the output buffers as the table the groups go in, and lays out
  /// what every row's claim on a slot needs. Nothing below runs until this
  /// has, and only a plan that groups calls it at all.
  void prepare(Value outputTable, ArrayRef<Type> outputFieldTypes, Value status);

  /// Accumulates one row into the group it belongs to.
  LogicalResult emitUpdate(AggregateOp aggregateOp, ArrayRef<FieldValue> row);

private:
  /// Room for `words` words of a row, in the unit's own frame. One array
  /// serves every row: it is written and read within the call below it.
  Value keyBuffer(size_t words);

  /// A key spelled the one way the table is to see it, so that two keys
  /// standing for one value are the same bits. Only a float needs it.
  FieldValue canonicalKey(FieldValue key);

  /// A payload as the single word the runtime is handed it in.
  Value valueBits(Value payload);

  /// Writes `values` into `buffer`, a word each, and answers with the mask
  /// of which of them are NULL. One function serves every row of a shape,
  /// so the name carries the types packed and which of them admit NULL,
  /// that being all the packing depends on.
  Value packWords(Value buffer, ArrayRef<FieldValue> values);
  func::FuncOp packWordsFunc(ArrayRef<FieldValue> values);

  /// The atomic this accumulator folds with.
  LLVM::AtomicBinOp atomicFold(const Accumulator &accumulator);

  /// Folds `value` into the measure the group at `slot` keeps in column
  /// `column`, while every other lane of the launch may be folding into
  /// the same slot at the same instant.
  void foldGroupAtomically(const Accumulator &accumulator, unsigned column, Value slot,
                           FieldValue value);
  func::FuncOp foldGroupAtomicallyFunc(const Accumulator &accumulator, bool nullable);

  EmitContext &context_;
  ColumnAccess &columns_;
  RowExpressionEmitter &expressions_;
  AggregateEmitter &aggregates_;

  OpBuilder &builder_;
  Location &loc_;

  /// The buffers the table is read out of, and the types of the columns in
  /// them: the keys first and then the measures, as `AggregateEmitter`
  /// counts them.
  Value outputTable_;
  SmallVector<Type> outputFieldTypes_;

  /// What the runtime is handed to find a row's slot: the table itself, the
  /// word it reports through, the keys it is handed one row at a time in,
  /// and what a measure of a group nothing has been folded into yet holds,
  /// which is written once and read at every claim.
  Value groupTable_;
  Value status_;
  Value keyWords_;
  Value measureIdentities_;
};

} // namespace mlir::meld

#endif // MELD_LIB_CONVERSION_GROUPEMITTER_H
