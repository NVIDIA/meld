//===- GroupEmitter.cpp - Rows into the groups they belong to ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "GroupEmitter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral foldGroupPrefix = "meld_fold_group_";

} // namespace

//===----------------------------------------------------------------------===//
// The table
//===----------------------------------------------------------------------===//

LogicalResult GroupEmitter::prepare(Value outputTable, ArrayRef<Type> outputFieldTypes,
                                    Value status, AggregateOp aggregateOp) {
  outputTable_ = outputTable;
  outputFieldTypes_ = SmallVector<Type>(outputFieldTypes);
  status_ = status;

  // Where every measure of a new group starts, which a table reads at
  // every claim: folding into an identity gives the value back, so a
  // group's first row needs no case of its own.
  measureIdentities_ =
      llvm::map_to_vector(aggregates_.accumulators(), [&](const Accumulator &accumulator) {
        return aggregates_.identityOf(accumulator);
      });

  StringRef name = context_.groupTableFor(aggregateOp);
  const GroupTableKind *kind = groupTableKindFor(name);
  if (!kind)
    return aggregateOp->emitError() << "no group table of kind '" << name << "'";

  // A table that will not serve this unit has already said why.
  slots_ = kind->open(*this);
  return success(slots_ != nullptr);
}

//===----------------------------------------------------------------------===//
// A row's group
//===----------------------------------------------------------------------===//

LogicalResult GroupEmitter::emitUpdate(AggregateOp aggregateOp, ArrayRef<FieldValue> row) {
  auto keys = expressions_.emitRegion(aggregateOp.getKeys(), row);
  if (failed(keys))
    return failure();
  for (FieldValue &key : *keys)
    key = keys_.canonical(key);

  auto arguments = aggregates_.measureArguments(row);
  if (failed(arguments))
    return failure();

  // A row the table had no room for folds into nothing.
  GroupSlot found = slots_->emitSlotOf(*keys);
  auto ifOp = builder_.create<scf::IfOp>(loc_, found.found);
  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(ifOp.thenBlock());
  Value slot = found.index;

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

    auto folded = aggregates_.foldAccumulator(accumulator, state, argument);
    columns_.storeField(outputTable_, column, fieldType, slot,
                        FieldValue{folded[0], context_.negate(aggregates_.measureHasAnswer(
                                                  accumulator, argument))});
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Folds every lane may be in at once
//===----------------------------------------------------------------------===//

void GroupEmitter::foldGroupAtomically(const Accumulator &accumulator, unsigned column, Value slot,
                                       FieldValue value) {
  // Named after the measure, the same as a fold the loop carries, though
  // there is no result to name and the call says so through its location.
  EmitSite::Scope fold(context_, accumulator.name, accumulator.source);

  // A count is the one measure with no value of its own to fold. What it
  // folds is one, at every row it counts, which the fold then treats as
  // any other contribution.
  Value contribution =
      accumulator.foldsValue() ? value.payload : context_.oneOf(accumulator.payload);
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
  LLVM::AtomicBinOp operation = *accumulator.fold->atomicFold(payload);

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
        Value at = columns_.payloadPointer(table, column, payload, slot);
        if (payload.getIntOrFloatBitWidth() > 64)
          addInTwoWords(at, folded);
        else
          builder_.create<LLVM::AtomicRMWOp>(loc_, operation, at, folded,
                                             LLVM::AtomicOrdering::monotonic);

        // Whether the group has an answer is the measure's own validity bit,
        // and a bit is only ever set into: a row that gives it one says so, a
        // row that does not leaves the bit as it found it.
        if (nullable)
          columns_.storeBit(columns_.validityPointer(table, column), slot, hasAnswer);

        builder_.create<func::ReturnOp>(loc_);
      });
}

// No card Meld targets has a 128-bit atomic add, so the low words are
// added with one and the high words with another, carrying in the one the
// low add carried out. Each lane's carry is exact for its own add, so the
// carries add up to the whole sum's. Nothing reads a total until the
// launch is over, so no one sees it between a lane's two adds.
void GroupEmitter::addInTwoWords(Value at, Value value) {
  Type i64 = builder_.getI64Type();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Value low = builder_.create<arith::TruncIOp>(loc_, i64, value);
  Value high = builder_.create<arith::TruncIOp>(
      loc_, i64,
      builder_.create<arith::ShRUIOp>(
          loc_, value, context_.constantOf(builder_.getIntegerAttr(value.getType(), 64))));

  Value before = builder_.create<LLVM::AtomicRMWOp>(loc_, LLVM::AtomicBinOp::add, at, low,
                                                    LLVM::AtomicOrdering::monotonic);
  Value after = builder_.create<arith::AddIOp>(loc_, before, low);
  Value carried = builder_.create<arith::ExtUIOp>(
      loc_, i64, builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ult, after, before));
  Value highAt = builder_.create<LLVM::GEPOp>(loc_, pointer, i64, at, ArrayRef<LLVM::GEPArg>{1});
  builder_.create<LLVM::AtomicRMWOp>(loc_, LLVM::AtomicBinOp::add, highAt,
                                     builder_.create<arith::AddIOp>(loc_, high, carried),
                                     LLVM::AtomicOrdering::monotonic);
}
