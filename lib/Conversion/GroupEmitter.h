//===- GroupEmitter.h - Rows into the groups they belong to -----*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Where a grouped aggregation keeps its running values: one slot to a
// group, somewhere in the output buffers. Which slot a row belongs in is
// the table's to answer, and `Conversion/GroupTableKind.h` is what
// answers it. Folding into the slot is arithmetic on a typed value, and
// the unit has both the value and the type, so that stays here.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_LIB_CONVERSION_GROUPEMITTER_H
#define MELD_LIB_CONVERSION_GROUPEMITTER_H

#include "AggregateEmitter.h"
#include "ColumnAccess.h"
#include "EmitContext.h"
#include "RowExpressionEmitter.h"
#include "RowKeys.h"

#include "meld/Conversion/GroupTableKind.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <memory>

namespace mlir::meld {

/// Accumulates rows into the groups of a table in the output buffers.
///
/// Also the table's site: what a `GroupTableKind` is lent to write its
/// code with is what this emitter has, forwarded. Privately, because the
/// table is the only caller.
class GroupEmitter : private GroupTableSite {
public:
  GroupEmitter(EmitContext &context, ColumnAccess &columns, RowExpressionEmitter &expressions,
               AggregateEmitter &aggregates, RowKeys &keys)
      : context_(context), columns_(columns), expressions_(expressions), aggregates_(aggregates),
        keys_(keys), builder_(context.builder()), loc_(context.loc()) {}

  /// Opens the table the groups go in over the output buffers, laying out
  /// what every row's search for a slot needs. Nothing below runs until
  /// this has, and only a plan that groups calls it at all.
  LogicalResult prepare(Value outputTable, ArrayRef<Type> outputFieldTypes, Value status,
                        AggregateOp aggregateOp);

  /// Accumulates one row into the group it belongs to.
  LogicalResult emitUpdate(AggregateOp aggregateOp, ArrayRef<FieldValue> row);

  /// Folds what the block kept of its groups' totals into the table.
  /// Below the loops, where every lane of the block passes.
  void finish();

private:
  OpBuilder &builder() override { return context_.builder(); }
  Location &loc() override { return context_.loc(); }
  Value constantOf(TypedAttr value) override { return context_.constantOf(value); }
  Value zeroOf(Type type) override { return context_.zeroOf(type); }
  Value oneOf(Type type) override { return context_.oneOf(type); }

  Value outputBuffers() override { return outputTable_; }
  Value bufferPointerAt(int64_t which) override {
    return columns_.loadBufferPointer(outputTable_, context_.constantIndex(which));
  }
  ArrayRef<Type> fieldTypes() override { return outputFieldTypes_; }
  int32_t keyColumns() override { return static_cast<int32_t>(aggregates_.groupKeys()); }
  int64_t keyWords() override {
    return keyColumns() +
           llvm::count_if(ArrayRef(outputFieldTypes_).take_front(keyColumns()),
                          [](Type type) { return isa<VarcharType>(valueTypeOf(type)); });
  }
  Value status() override { return status_; }
  ArrayRef<Value> measureIdentities() override { return measureIdentities_; }
  Value wordBuffer(int64_t words) override { return keys_.buffer(words); }
  Value packWords(Value buffer, ArrayRef<FieldValue> values) override {
    return keys_.pack(buffer, values);
  }
  bool shared() override { return context_.onGpu(); }
  void storeField(int64_t column, Value slot, FieldValue value) override {
    columns_.storeField(outputTable_, column, outputFieldTypes_[column], slot, value);
  }
  LLVM::LLVMFuncOp runtimeFunction(StringRef name, Type result, ArrayRef<Type> arguments) override {
    return context_.runtimeFunction(name, result, arguments);
  }

  /// Folds `value` into the measure the group at `slot` keeps in column
  /// `column`, while every other lane of the launch may be folding into
  /// the same slot at the same instant.
  void foldGroupAtomically(const Accumulator &accumulator, unsigned column, Value slot,
                           FieldValue value);
  func::FuncOp foldGroupAtomicallyFunc(const Accumulator &accumulator, bool nullable);

  /// Adds the 128-bit `value` into the one at `at`, which every lane may be
  /// adding into at once.
  void addInTwoWords(Value at, Value value);

  /// Folds a row into its group the way `GroupFolds::Warp` says: the lanes
  /// of the warp on the same slot add up what they bring, and the lowest
  /// of them folds the total in, into the block's totals where `entry`,
  /// the lowest lane's, names an entry of the cache that keeps them.
  void emitWarpFolds(GroupSlot found, ArrayRef<FieldValue> arguments, Value mask = Value(),
                     Value peers = Value(), Value entry = Value());

  /// The slot of `keys` as the lanes of the warp holding the same keys
  /// find it together: the lowest of them asks the table and the rest are
  /// told. Only keys whose bits are their value can be matched like that.
  static bool matchesByBits(ArrayRef<FieldValue> keys);
  /// `mask` and `peers` are what `emitWarpFolds` would otherwise work out
  /// again: lanes with the same keys are the lanes on the same slot.
  /// `entry` is the lowest lane's entry of the cache, as `slotOf` says.
  GroupSlot emitSharedSlotOf(ArrayRef<FieldValue> keys, Value &mask, Value &peers, Value &entry);

  /// The slot of `keys`, through the block's cache of slots where the unit
  /// keeps one and from the table where it does not. Where it gives one,
  /// `entry` is the i64 entry of the cache naming the slot, or -1.
  GroupSlot slotOf(ArrayRef<FieldValue> keys, Value *entry = nullptr);

  /// Lays out the block's cache of slots in shared memory and clears it,
  /// where every key fits in words the cache can compare. Above the loops,
  /// where every lane of the block passes.
  void prepareSlotCache();

  /// The slot of `keys` as the block's cache has it, and from the table,
  /// which the cache then learns, where it has not.
  GroupSlot emitCachedSlotOf(ArrayRef<FieldValue> keys, Value *entry);

  /// Lays out, beside the cache, every entry's own running totals, where
  /// every measure's fold has an atomic shared memory can take.
  void prepareCacheTotals();

  /// Where `entry` keeps its running total of measure `measure`.
  Value cacheTotalAt(Value entry, int64_t measure);

  /// The words that say exactly which group `keys` name, as the cache
  /// compares them, or nothing where they are not the words it was laid
  /// out for. `cacheable` says whether this row's keys fit in them: a
  /// string longer than a word does not.
  std::optional<SmallVector<Value>> cacheWordsOf(ArrayRef<FieldValue> keys, Value &cacheable);

  /// A string of up to a word, its bytes in a word.
  Value stringWord(Value view);

  /// `value` as the lane `source` of the lanes in `mask` holds it.
  Value shuffleFrom(Value mask, Value value, Value source);

  /// The one of `left` and `right` together that folding both into a slot
  /// would leave, or null where the fold has no such arithmetic.
  Value combine(LLVM::AtomicBinOp operation, Value left, Value right);
  static bool combines(LLVM::AtomicBinOp operation);

  EmitContext &context_;
  ColumnAccess &columns_;
  RowExpressionEmitter &expressions_;
  AggregateEmitter &aggregates_;
  RowKeys &keys_;

  OpBuilder &builder_;
  Location &loc_;

  /// The buffers the table is read out of, and the types of the columns in
  /// them: the keys first and then the measures, as `AggregateEmitter`
  /// counts them.
  Value outputTable_;
  SmallVector<Type> outputFieldTypes_;

  /// The word the unit reports through, which is how a table says it is
  /// full, and what a measure of a group nothing has been folded into yet
  /// holds.
  Value status_;
  SmallVector<Value> measureIdentities_;

  /// The table, once opened over those buffers.
  std::unique_ptr<GroupTableSlots> slots_;

  /// Whether rows fold the way `GroupFolds::Warp` says, which takes every
  /// measure's fold having arithmetic to add two lanes' worth up with.
  bool warpFolds_ = false;

  /// The block's cache of slots: each entry's state, the slot it names, and
  /// the words of its keys, `cacheWords_` an entry. No words, no cache.
  Value cacheStates_;
  Value cacheSlots_;
  Value cacheKeys_;
  int64_t cacheWords_ = 0;

  /// Every entry's running totals, `totalWords_` an entry, measure by
  /// measure at `totalOffsets_`. No words, no totals: rows fold into the
  /// table. Where a measure admits NULL, a word after the measures' has a
  /// bit for each saying whether the block gave it an answer.
  Value cacheTotals_;
  SmallVector<int64_t> totalOffsets_;
  int64_t totalWords_ = 0;
  bool cachesAnswers_ = false;
};

} // namespace mlir::meld

#endif // MELD_LIB_CONVERSION_GROUPEMITTER_H
