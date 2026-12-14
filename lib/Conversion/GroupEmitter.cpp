//===- GroupEmitter.cpp - Rows into the groups they belong to ---*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "GroupEmitter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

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

  warpFolds_ = context_.foldsGroupsByWarp() &&
               llvm::all_of(aggregates_.accumulators(), [&](const Accumulator &accumulator) {
                 return combines(*accumulator.fold->atomicFold(accumulator.payload));
               });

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
  Value mask, peers;
  GroupSlot found = warpFolds_ && matchesByBits(*keys) ? emitSharedSlotOf(*keys, mask, peers)
                                                       : slots_->emitSlotOf(*keys);
  if (warpFolds_) {
    emitWarpFolds(found, *arguments, mask, peers);
    return success();
  }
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
//   @meld_fold_group_fmaximum_nullable_f64(%arg0: !llvm.ptr, %arg1: index, %arg2: index,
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

//===----------------------------------------------------------------------===//
// Folds a warp adds up first
//===----------------------------------------------------------------------===//

bool GroupEmitter::combines(LLVM::AtomicBinOp operation) {
  switch (operation) {
  case LLVM::AtomicBinOp::add:
  case LLVM::AtomicBinOp::fadd:
  case LLVM::AtomicBinOp::min:
  case LLVM::AtomicBinOp::max:
  case LLVM::AtomicBinOp::umin:
  case LLVM::AtomicBinOp::umax:
  case LLVM::AtomicBinOp::fmin:
  case LLVM::AtomicBinOp::fmax:
  case LLVM::AtomicBinOp::fminimum:
  case LLVM::AtomicBinOp::fmaximum:
    return true;
  default:
    return false;
  }
}

Value GroupEmitter::combine(LLVM::AtomicBinOp operation, Value left, Value right) {
  switch (operation) {
  case LLVM::AtomicBinOp::add:
    return builder_.create<arith::AddIOp>(loc_, left, right);
  case LLVM::AtomicBinOp::fadd:
    return builder_.create<arith::AddFOp>(loc_, left, right);
  case LLVM::AtomicBinOp::min:
    return builder_.create<arith::MinSIOp>(loc_, left, right);
  case LLVM::AtomicBinOp::max:
    return builder_.create<arith::MaxSIOp>(loc_, left, right);
  case LLVM::AtomicBinOp::umin:
    return builder_.create<arith::MinUIOp>(loc_, left, right);
  case LLVM::AtomicBinOp::umax:
    return builder_.create<arith::MaxUIOp>(loc_, left, right);
  case LLVM::AtomicBinOp::fmin:
    return builder_.create<arith::MinNumFOp>(loc_, left, right);
  case LLVM::AtomicBinOp::fmax:
    return builder_.create<arith::MaxNumFOp>(loc_, left, right);
  case LLVM::AtomicBinOp::fminimum:
    return builder_.create<arith::MinimumFOp>(loc_, left, right);
  case LLVM::AtomicBinOp::fmaximum:
    return builder_.create<arith::MaximumFOp>(loc_, left, right);
  default:
    return Value();
  }
}

// A shuffle moves 32 bits, so a wider value goes over a word at a time and
// a narrower one widened to a word.
Value GroupEmitter::shuffleFrom(Value mask, Value value, Value source) {
  Type type = value.getType();
  unsigned bits = type.getIntOrFloatBitWidth();
  Type i32 = builder_.getI32Type();
  Type bitsType = builder_.getIntegerType(bits);
  Value word =
      isa<FloatType>(type) ? builder_.create<arith::BitcastOp>(loc_, bitsType, value) : value;
  Value clamp = context_.constantOf(builder_.getI32IntegerAttr(31));
  auto shuffle = [&](Value piece) -> Value {
    return builder_.create<NVVM::ShflOp>(loc_, i32, mask, piece, source, clamp, NVVM::ShflKind::idx,
                                         UnitAttr());
  };

  Value moved;
  if (bits <= 32) {
    Value piece = bits < 32 ? builder_.create<arith::ExtUIOp>(loc_, i32, word) : word;
    moved = shuffle(piece);
    if (bits < 32)
      moved = builder_.create<arith::TruncIOp>(loc_, bitsType, moved);
  } else {
    moved = context_.zeroOf(bitsType);
    for (unsigned at = 0; at < bits; at += 32) {
      Value shift = context_.constantOf(builder_.getIntegerAttr(bitsType, at));
      Value piece = builder_.create<arith::TruncIOp>(
          loc_, i32, at ? builder_.create<arith::ShRUIOp>(loc_, word, shift) : word);
      Value back = builder_.create<arith::ExtUIOp>(loc_, bitsType, shuffle(piece));
      if (at)
        back = builder_.create<arith::ShLIOp>(loc_, back, shift);
      moved = builder_.create<arith::OrIOp>(loc_, moved, back);
    }
  }
  return isa<FloatType>(type) ? builder_.create<arith::BitcastOp>(loc_, type, moved) : moved;
}

// The lanes on one slot, the peers, add up in at most five rounds whatever
// their number, each lane at an even rank among the peers still in taking
// in the next one's total and every odd one dropping out; the lowest lane
// is left with the whole. Lanes alone on their slot are done before the
// first round. A lane with no slot keys on -1, so it only ever meets other
// lanes with none, and folds nothing.
//
// Every lane that came this far takes part, which is whatever the warp has
// active here: rows a filter dropped, or lanes out of rows, are elsewhere.
void GroupEmitter::emitWarpFolds(GroupSlot found, ArrayRef<FieldValue> arguments, Value mask,
                                 Value peers) {
  Type i1 = builder_.getI1Type();
  Type i32 = builder_.getI32Type();
  Type i64 = builder_.getI64Type();
  auto i32Constant = [&](int64_t value) {
    return context_.constantOf(builder_.getI32IntegerAttr(static_cast<int32_t>(value)));
  };
  auto isTrue = [](Value value) { return matchPattern(value, m_One()); };

  // What each measure brings, already its fold's identity where the row
  // does not count, and whether it gives the group an answer. Only an
  // answer that is not always yes needs to travel.
  auto accumulators = aggregates_.accumulators();
  SmallVector<Value> values;
  SmallVector<Value> answers;
  SmallVector<LLVM::AtomicBinOp> operations;
  for (auto [accumulator, argument] : llvm::zip_equal(accumulators, arguments)) {
    EmitSite::Scope fold(context_, accumulator.name, accumulator.source);
    Value contribution =
        accumulator.foldsValue() ? argument.payload : context_.oneOf(accumulator.payload);
    Value counts = aggregates_.measureCounts(accumulator, argument);
    if (!isTrue(counts))
      contribution = builder_.create<arith::SelectOp>(loc_, counts, contribution,
                                                      aggregates_.identityOf(accumulator));
    values.push_back(contribution);
    answers.push_back(aggregates_.measureHasAnswer(accumulator, argument));
    operations.push_back(*accumulator.fold->atomicFold(accumulator.payload));
  }
  if (!peers) {
    Value slot = builder_.create<arith::IndexCastOp>(loc_, i64, found.index);
    Value key = builder_.create<arith::SelectOp>(
        loc_, found.found, slot, context_.constantOf(builder_.getI64IntegerAttr(-1)));
    mask = builder_
               .create<LLVM::CallIntrinsicOp>(
                   loc_, i32, builder_.getStringAttr("llvm.nvvm.activemask"), ValueRange{})
               .getResult(0);
    peers = builder_.create<NVVM::MatchSyncOp>(loc_, i32, mask, key, NVVM::MatchSyncKind::any);
  }
  Value lane = builder_.create<NVVM::LaneIdOp>(loc_, i32);
  Value one = i32Constant(1);
  Value below =
      builder_.create<arith::SubIOp>(loc_, builder_.create<arith::ShLIOp>(loc_, one, lane), one);
  Value rank =
      builder_.create<LLVM::CtPopOp>(loc_, i32, builder_.create<arith::AndIOp>(loc_, peers, below));
  Value above = builder_.create<arith::AndIOp>(
      loc_, peers, builder_.create<arith::ShLIOp>(loc_, i32Constant(0xfffffffe), lane));

  // A group has an answer where any of its peers gives it one, which one
  // vote says for all of them at once.
  for (Value &answer : answers) {
    if (isTrue(answer))
      continue;
    Value voted =
        builder_.create<NVVM::VoteSyncOp>(loc_, i32, mask, answer, NVVM::VoteSyncKind::ballot);
    answer = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne,
                                            builder_.create<arith::AndIOp>(loc_, voted, peers),
                                            i32Constant(0));
  }

  SmallVector<Value> initial{rank, above};
  initial.append(values);
  SmallVector<Type> types =
      llvm::map_to_vector(initial, [](Value value) { return value.getType(); });
  SmallVector<Location> locations(types.size(), loc_);

  auto whileOp = builder_.create<scf::WhileOp>(loc_, types, initial);
  {
    OpBuilder::InsertionGuard guard(builder_);
    Block *before = builder_.createBlock(&whileOp.getBefore(), {}, types, locations);
    Value left = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne,
                                                before->getArgument(1), i32Constant(0));
    Value anyLeft =
        builder_.create<NVVM::VoteSyncOp>(loc_, i1, mask, left, NVVM::VoteSyncKind::any);
    builder_.create<scf::ConditionOp>(loc_, anyLeft, before->getArguments());

    Block *after = builder_.createBlock(&whileOp.getAfter(), {}, types, locations);
    Value rankNow = after->getArgument(0);
    Value aboveNow = after->getArgument(1);
    Value hasNext =
        builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne, aboveNow, i32Constant(0));
    Value next = builder_.create<LLVM::CountTrailingZerosOp>(loc_, i32, aboveNow,
                                                             builder_.getBoolAttr(false));
    Value source = builder_.create<arith::SelectOp>(loc_, hasNext, next, lane);
    Value even = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq,
                                                builder_.create<arith::AndIOp>(loc_, rankNow, one),
                                                i32Constant(0));
    Value take = builder_.create<arith::AndIOp>(loc_, even, hasNext);

    SmallVector<Value> carried;
    Value stillIn =
        builder_.create<NVVM::VoteSyncOp>(loc_, i32, mask, even, NVVM::VoteSyncKind::ballot);
    carried.push_back(builder_.create<arith::ShRUIOp>(loc_, rankNow, one));
    carried.push_back(builder_.create<arith::AndIOp>(loc_, aboveNow, stillIn));
    for (auto [index, operation] : llvm::enumerate(operations)) {
      Value mine = after->getArgument(2 + index);
      Value theirs = shuffleFrom(mask, mine, source);
      carried.push_back(
          builder_.create<arith::SelectOp>(loc_, take, combine(operation, mine, theirs), mine));
    }
    builder_.create<scf::YieldOp>(loc_, carried);
  }

  Value lowest =
      builder_.create<LLVM::CountTrailingZerosOp>(loc_, i32, peers, builder_.getBoolAttr(false));
  Value leads = builder_.create<arith::AndIOp>(
      loc_, found.found,
      builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq, lane, lowest));
  auto ifOp = builder_.create<scf::IfOp>(loc_, leads);
  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(ifOp.thenBlock());
  for (auto [index, accumulator] : llvm::enumerate(accumulators)) {
    EmitSite::Scope fold(context_, accumulator.name, accumulator.source);
    unsigned column = aggregates_.groupKeys() + index;
    bool nullable = isa<NullableType>(outputFieldTypes_[column]);
    builder_.create<func::CallOp>(loc_, foldGroupAtomicallyFunc(accumulator, nullable),
                                  ValueRange{outputTable_, context_.constantIndex(column),
                                             found.index, whileOp.getResult(2 + index),
                                             context_.constantTrue(), answers[index]});
  }
}

//===----------------------------------------------------------------------===//
// Slots a warp looks up together
//===----------------------------------------------------------------------===//

bool GroupEmitter::matchesByBits(ArrayRef<FieldValue> keys) {
  return llvm::all_of(keys, [](const FieldValue &key) {
    return isa<IntegerType, FloatType>(key.payload.getType());
  });
}

// Lanes with the same keys share a group, so asking the table once for all
// of them is as good as asking for each, and leaves the others nothing to
// contend over. Keys arrive canonical and a NULL's payload is zero, so two
// rows have the same keys exactly when their bits and NULL flags agree.
GroupSlot GroupEmitter::emitSharedSlotOf(ArrayRef<FieldValue> keys, Value &mask, Value &peers) {
  Type i32 = builder_.getI32Type();
  Type i64 = builder_.getI64Type();
  mask = builder_
             .create<LLVM::CallIntrinsicOp>(
                 loc_, i32, builder_.getStringAttr("llvm.nvvm.activemask"), ValueRange{})
             .getResult(0);
  peers = mask;
  auto matchOn = [&](Value word) {
    Value matched =
        builder_.create<NVVM::MatchSyncOp>(loc_, i32, mask, word, NVVM::MatchSyncKind::any);
    peers = builder_.create<arith::AndIOp>(loc_, peers, matched);
  };
  for (const FieldValue &key : keys) {
    Value payload = key.payload;
    unsigned bits = payload.getType().getIntOrFloatBitWidth();
    Type bitsType = builder_.getIntegerType(bits);
    if (isa<FloatType>(payload.getType()))
      payload = builder_.create<arith::BitcastOp>(loc_, bitsType, payload);
    for (unsigned at = 0; at < bits; at += 64) {
      Value piece = payload;
      if (at)
        piece = builder_.create<arith::ShRUIOp>(
            loc_, piece, context_.constantOf(builder_.getIntegerAttr(bitsType, at)));
      if (bits > 64)
        piece = builder_.create<arith::TruncIOp>(loc_, i64, piece);
      else if (bits < 64)
        piece = builder_.create<arith::ExtUIOp>(loc_, i64, piece);
      matchOn(piece);
    }
    if (key.nullable())
      matchOn(builder_.create<arith::ExtUIOp>(loc_, i32, key.isNull));
  }

  Value lane = builder_.create<NVVM::LaneIdOp>(loc_, i32);
  Value lowest =
      builder_.create<LLVM::CountTrailingZerosOp>(loc_, i32, peers, builder_.getBoolAttr(false));
  Value leads = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq, lane, lowest);
  Value none = context_.constantOf(builder_.getI64IntegerAttr(-1));
  auto ifOp = builder_.create<scf::IfOp>(loc_, TypeRange{i64}, leads, /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    GroupSlot asked = slots_->emitSlotOf(keys);
    Value index = builder_.create<arith::IndexCastOp>(loc_, i64, asked.index);
    builder_.create<scf::YieldOp>(
        loc_, ValueRange{builder_.create<arith::SelectOp>(loc_, asked.found, index, none)});
    builder_.setInsertionPointToStart(ifOp.elseBlock());
    builder_.create<scf::YieldOp>(loc_, ValueRange{none});
  }

  Value slot = shuffleFrom(mask, ifOp.getResult(0), lowest);
  Value found =
      builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sge, slot, context_.zeroOf(i64));
  return {builder_.create<arith::IndexCastOp>(loc_, builder_.getIndexType(), slot), found};
}
