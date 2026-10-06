//===- GroupEmitter.cpp - Rows into the groups they belong to ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "GroupEmitter.h"

#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral foldGroupPrefix = "meld_fold_group_";
constexpr StringLiteral packWordsPrefix = "meld_pack_words";

} // namespace

//===----------------------------------------------------------------------===//
// The table
//===----------------------------------------------------------------------===//

void GroupEmitter::prepare(Value outputTable, ArrayRef<Type> outputFieldTypes, Value status) {
  outputTable_ = outputTable;
  outputFieldTypes_ = SmallVector<Type>(outputFieldTypes);
  status_ = status;

  // What it takes to read the output buffers as a hash table follows the
  // columns: one pointer, which the unit hands to the runtime unread.
  groupTable_ = columns_.loadBufferPointer(
      outputTable_,
      context_.constantIndex(outputFieldTypes_.size() * ExecutionUnitABI::pointersPerColumn +
                             ExecutionUnitABI::groupTablePointerOffset));
  keyWords_ = keyBuffer(aggregates_.groupKeys());

  // Where every measure of a new group starts. It is the same at every
  // row, so it is written once here and read at every claim.
  measureIdentities_ = keyBuffer(aggregates_.accumulators().size());
  packWords(measureIdentities_,
            llvm::map_to_vector(aggregates_.accumulators(), [&](const Accumulator &accumulator) {
              return FieldValue{aggregates_.identityOf(accumulator), Value()};
            }));
}

Value GroupEmitter::keyBuffer(size_t words) {
  // Never nothing: an aggregation with no measures still hands the call a
  // pointer, and a buffer of no words is one nothing is read through.
  Value count = context_.constantI64(std::max<int64_t>(static_cast<int64_t>(words), 1));
  return builder_.create<LLVM::AllocaOp>(loc_, LLVM::LLVMPointerType::get(builder_.getContext()),
                                         builder_.getI64Type(), count);
}

//===----------------------------------------------------------------------===//
// Keys as the runtime sees them
//===----------------------------------------------------------------------===//

FieldValue GroupEmitter::canonicalKey(FieldValue key) {
  auto floatType = dyn_cast<FloatType>(key.payload.getType());
  if (!floatType)
    return key;

  // Grouping asks whether two keys are the same value, which is not the
  // question floating-point equality answers: to it a NaN is not even
  // itself, and -0.0 and 0.0 are one value though their bits differ. Both
  // are the wrong way round for a group, so adding zero settles the
  // second, which leaves every other value alone, and one NaN is made to
  // stand for all of them. What is left is a key that says the same thing
  // as its bits, which is all the table compares.
  Value isNan =
      builder_.create<arith::CmpFOp>(loc_, arith::CmpFPredicate::UNO, key.payload, key.payload);
  Value quietNan = context_.constantOf(
      builder_.getFloatAttr(floatType, APFloat::getQNaN(floatType.getFloatSemantics())));
  Value signless = builder_.create<arith::AddFOp>(loc_, key.payload, context_.zeroOf(floatType));
  return FieldValue{builder_.create<arith::SelectOp>(loc_, isNan, quietNan, signless), key.isNull};
}

Value GroupEmitter::valueBits(Value payload) {
  Type i64 = builder_.getI64Type();
  if (auto floatType = dyn_cast<FloatType>(payload.getType()))
    payload = builder_.create<arith::BitcastOp>(loc_, builder_.getIntegerType(floatType.getWidth()),
                                                payload);
  if (payload.getType() == i64)
    return payload;
  return builder_.create<arith::ExtUIOp>(loc_, i64, payload);
}

Value GroupEmitter::packWords(Value buffer, ArrayRef<FieldValue> values) {
  // A buffer of no words is one nothing is written to, and nothing is the
  // NULL of nothing either.
  if (values.empty())
    return context_.constantI64(0);

  SmallVector<Value> arguments{buffer};
  for (const FieldValue &value : values) {
    arguments.push_back(value.payload);
    if (value.nullable())
      arguments.push_back(value.isNull);
  }
  return builder_.create<func::CallOp>(loc_, packWordsFunc(values), arguments).getResult(0);
}

// Resulting function signature, the buffer first and then a value and, where
// it has one, its flag:
//   @meld_pack_words_nullable_f64_i64(%arg0: !llvm.ptr, %arg1: f64, %arg2: i1,
//                                     %arg3: i64) -> i64
func::FuncOp GroupEmitter::packWordsFunc(ArrayRef<FieldValue> values) {
  Type i1 = builder_.getI1Type();
  Type i64 = builder_.getI64Type();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());

  // Which word a value goes in is where it stands among them, so the
  // types in order are the whole of what tells two packings apart.
  std::string name = packWordsPrefix.str();
  llvm::raw_string_ostream nameStream(name);
  SmallVector<Type> argumentTypes{pointer};
  for (const FieldValue &value : values) {
    nameStream << "_";
    if (value.nullable())
      nameStream << "nullable_";
    nameStream << value.payload.getType();

    argumentTypes.push_back(value.payload.getType());
    if (value.nullable())
      argumentTypes.push_back(i1);
  }

  return context_.emitOrLookupFunc(
      name, builder_.getFunctionType(argumentTypes, {i64}), [&](Block *entry) {
        Value buffer = entry->getArgument(0);
        unsigned argument = 1;

        Value nulls = context_.constantI64(0);
        for (auto [position, value] : llvm::enumerate(values)) {
          Value payload = entry->getArgument(argument++);
          Value at = builder_.create<LLVM::GEPOp>(loc_, pointer, i64, buffer,
                                                  ValueRange{context_.constantI64(position)});
          builder_.create<LLVM::StoreOp>(loc_, valueBits(payload), at);

          if (!value.nullable())
            continue;
          Value bit = builder_.create<arith::ShLIOp>(
              loc_, builder_.create<arith::ExtUIOp>(loc_, i64, entry->getArgument(argument++)),
              context_.constantI64(position));
          nulls = builder_.create<arith::OrIOp>(loc_, nulls, bit);
        }

        builder_.create<func::ReturnOp>(loc_, nulls);
      });
}

//===----------------------------------------------------------------------===//
// A row's group
//===----------------------------------------------------------------------===//

LogicalResult GroupEmitter::emitUpdate(AggregateOp aggregateOp, ArrayRef<FieldValue> row) {
  FailureOr<SmallVector<FieldValue>> keys = expressions_.emitRegion(aggregateOp.getKeys(), row);
  if (failed(keys))
    return failure();
  for (FieldValue &key : *keys)
    key = canonicalKey(key);

  FailureOr<SmallVector<FieldValue>> arguments = aggregates_.measureArguments(row);
  if (failed(arguments))
    return failure();

  // Which slot a row's keys belong in is a question about memory: probing
  // a table, and claiming a slot in it if this is the group's first row.
  // Nothing in it depends on the plan, so the runtime answers it, and all
  // the unit says is what the keys came to — a word each, and which of
  // them are NULL.
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Type i64 = builder_.getI64Type();
  LLVM::LLVMFuncOp find =
      context_.runtimeFunction("meld_group_slot", i64, {pointer, pointer, pointer, i64, pointer});

  Value keyNulls = packWords(keyWords_, *keys);
  auto callOp = builder_.create<LLVM::CallOp>(
      loc_, find, ValueRange{groupTable_, status_, keyWords_, keyNulls, measureIdentities_});

  // A row the table had no room for folds into nothing.
  Value hasSlot = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sge,
                                                 callOp.getResult(), context_.constantI64(0));
  auto ifOp = builder_.create<scf::IfOp>(loc_, hasSlot);
  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(ifOp.thenBlock());

  Value slot =
      builder_.create<arith::IndexCastOp>(loc_, builder_.getIndexType(), callOp.getResult());

  // Folding a row into the group is arithmetic on a typed value, and the
  // unit has both the value and the type, so it stays here. A running
  // total is already in the shape it will be answered in: the fold reads
  // the group's column back, folds, and writes it where it was.
  //
  // It needs no flag saying whether the measure has seen a value, because
  // the slot started at the aggregate's identity and folding into an
  // identity gives the value back. The answer still needs the flag, and
  // it is the column's validity bit: a bit of the bitmap is only ever set
  // into, so writing at every row whether the measure has an answer leaves
  // behind whether it ever did.
  for (auto [measure, accumulator] : llvm::enumerate(aggregates_.accumulators())) {
    unsigned column = aggregates_.groupKeys() + measure;
    Type fieldType = outputFieldTypes_[column];
    FieldValue argument = (*arguments)[measure];

    // One table, shared by every lane of a launch, so a fold that reads
    // and writes back is a fold another lane can be halfway through.
    if (context_.onGpu()) {
      foldGroupAtomically(accumulator, column, slot, argument);
      continue;
    }

    SmallVector<Value> state{columns_.loadPayload(outputTable_, context_.constantIndex(column),
                                                  context_.payloadType(fieldType), slot)};
    if (accumulator.tracksSeen())
      state.push_back(context_.constantTrue());

    SmallVector<Value> folded = aggregates_.foldAccumulator(accumulator, state, argument);
    columns_.storeField(outputTable_, column, fieldType, slot,
                        FieldValue{folded[0], context_.negate(aggregates_.measureHasAnswer(
                                                  accumulator, argument))});
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Folds every lane may be in at once
//===----------------------------------------------------------------------===//

LLVM::AtomicBinOp GroupEmitter::atomicFold(const Accumulator &accumulator) {
  bool isFloat = isa<FloatType>(accumulator.payload);
  switch (accumulator.kind) {
  case AggregateKind::Count:
    return LLVM::AtomicBinOp::add;
  case AggregateKind::Sum:
    return isFloat ? LLVM::AtomicBinOp::fadd : LLVM::AtomicBinOp::add;
  case AggregateKind::Min:
    // NB: Use the NaN-propagating minimum for floating point numbers.
    return isFloat ? LLVM::AtomicBinOp::fminimum : LLVM::AtomicBinOp::min;
  case AggregateKind::Max:
    return isFloat ? LLVM::AtomicBinOp::fmaximum : LLVM::AtomicBinOp::max;
  }
  llvm_unreachable("an unhandled aggregate kind");
}

void GroupEmitter::foldGroupAtomically(const Accumulator &accumulator, unsigned column, Value slot,
                                       FieldValue value) {
  // A count is the one measure with no value of its own to fold. What it
  // folds is one, at every row it counts, which the fold then treats as
  // any other contribution.
  Value contribution = accumulator.kind == AggregateKind::Count
                           ? context_.oneOf(accumulator.payload)
                           : value.payload;
  bool nullable = isa<NullableType>(outputFieldTypes_[column]);
  builder_.create<func::CallOp>(loc_, foldGroupAtomicallyFunc(accumulator, nullable),
                                ValueRange{outputTable_, context_.constantIndex(column), slot,
                                           contribution,
                                           aggregates_.measureCounts(accumulator, value),
                                           aggregates_.measureHasAnswer(accumulator, value)});
}

// Resulting function signature, where the name says which atomic folds and
// whether the measure admits NULL:
//   @meld_fold_group_fminimum_nullable_f64(%arg0: !llvm.ptr, %arg1: index, %arg2: index,
//                                          %arg3: f64, %arg4: i1, %arg5: i1)
//
// Whether the row counts and whether the measure has an answer are two
// arguments because for a count they differ, and because they are what two
// measures sharing this function disagree about: a SUM of i64 and a COUNT
// both add into an i64 from zero, so both are @meld_fold_group_add_i64.
func::FuncOp GroupEmitter::foldGroupAtomicallyFunc(const Accumulator &accumulator, bool nullable) {
  Type payload = accumulator.payload;
  LLVM::AtomicBinOp operation = atomicFold(accumulator);

  std::string name = foldGroupPrefix.str() + LLVM::stringifyAtomicBinOp(operation).str() + "_";
  if (nullable)
    name += "nullable_";
  llvm::raw_string_ostream(name) << payload;

  Type i1 = builder_.getI1Type();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      name, builder_.getFunctionType({pointer, indexType, indexType, payload, i1, i1}, {}),
      [&](Block *entry) {
        Value table = entry->getArgument(0);
        Value column = entry->getArgument(1);
        Value slot = entry->getArgument(2);
        Value contribution = entry->getArgument(3);
        Value counts = entry->getArgument(4);
        Value hasAnswer = entry->getArgument(5);

        // A row the measure does not count folds the aggregate's identity in
        // rather than branching around the fold: folding an identity leaves a
        // running total as it was, which is what a NULL is to do to it.
        Value folded = builder_.create<arith::SelectOp>(loc_, counts, contribution,
                                                        aggregates_.identityOf(accumulator));
        builder_.create<LLVM::AtomicRMWOp>(loc_, operation,
                                           columns_.payloadPointer(table, column, payload, slot),
                                           folded, LLVM::AtomicOrdering::monotonic);

        // Whether the group has an answer is the measure's own validity bit,
        // and a bit is only ever set into: a row that gives it one says so, a
        // row that does not leaves the bit as it found it.
        if (nullable)
          columns_.storeBit(columns_.validityPointer(table, column), slot, hasAnswer);

        builder_.create<func::ReturnOp>(loc_);
      });
}
