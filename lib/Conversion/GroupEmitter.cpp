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

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral foldGroupPrefix = "meld_fold_group_";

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
  keyWords_ = keys_.buffer(aggregates_.groupKeys());

  // Where every measure of a new group starts. It is the same at every
  // row, so it is written once here and read at every claim.
  measureIdentities_ = keys_.buffer(aggregates_.accumulators().size());
  keys_.pack(measureIdentities_,
             llvm::map_to_vector(aggregates_.accumulators(), [&](const Accumulator &accumulator) {
               return FieldValue{aggregates_.identityOf(accumulator), Value()};
             }));
}

//===----------------------------------------------------------------------===//
// A row's group
//===----------------------------------------------------------------------===//

LogicalResult GroupEmitter::emitUpdate(AggregateOp aggregateOp, ArrayRef<FieldValue> row) {
  FailureOr<SmallVector<FieldValue>> keys = expressions_.emitRegion(aggregateOp.getKeys(), row);
  if (failed(keys))
    return failure();
  for (FieldValue &key : *keys)
    key = keys_.canonical(key);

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

  Value keyNulls = keys_.pack(keyWords_, *keys);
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
