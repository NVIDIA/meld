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
  if (!slots_)
    return failure();

  // A table addressed by key finds a slot as cheaply as the cache would.
  if (context_.onGpu() && !context_.lanesAreExternal() && name == openAddressingGroupTableKind)
    prepareSlotCache();
  return success();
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
  Value mask, peers, entry;
  GroupSlot found = warpFolds_ && matchesByBits(*keys)
                        ? emitSharedSlotOf(*keys, mask, peers, entry)
                        : slotOf(*keys, warpFolds_ ? &entry : nullptr);
  if (warpFolds_) {
    emitWarpFolds(found, *arguments, mask, peers, entry);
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
  Type pointer = at.getType();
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
                                 Value peers, Value entry) {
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

  // A group the block's cache names keeps a running total of the block's
  // own there, which the block folds into the table once, when it is done,
  // and so does whether each measure has an answer: a bit of the entry's
  // own, set only where it is not set already, rather than the table's.
  if (cacheTotals_ && entry) {
    auto privately =
        builder_.create<scf::IfOp>(loc_,
                                   builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sge,
                                                                  entry, context_.constantI64(0)),
                                   /*withElseRegion=*/true);
    builder_.setInsertionPointToStart(privately.thenBlock());
    for (auto [index, accumulator] : llvm::enumerate(accumulators)) {
      EmitSite::Scope fold(context_, accumulator.name, accumulator.source);
      Value at = cacheTotalAt(entry, static_cast<int64_t>(index));
      Value value = whileOp.getResult(2 + index);
      if (accumulator.payload.getIntOrFloatBitWidth() > 64)
        addInTwoWords(at, value);
      else
        builder_.create<LLVM::AtomicRMWOp>(loc_, operations[index], at, value,
                                           LLVM::AtomicOrdering::monotonic);
    }
    if (cachesAnswers_) {
      Type i64 = builder_.getI64Type();
      Value answered = context_.constantI64(0);
      for (auto [index, answer] : llvm::enumerate(answers)) {
        if (!isa<NullableType>(outputFieldTypes_[aggregates_.groupKeys() + index]))
          continue;
        answered = builder_.create<arith::OrIOp>(
            loc_, answered,
            builder_.create<arith::ShLIOp>(loc_, builder_.create<arith::ExtUIOp>(loc_, i64, answer),
                                           context_.constantI64(static_cast<int64_t>(index))));
      }
      Value at = cacheTotalAt(entry, static_cast<int64_t>(accumulators.size()));
      Value held = builder_.create<LLVM::LoadOp>(loc_, i64, at);
      Value unset = builder_.create<arith::AndIOp>(
          loc_, answered, builder_.create<arith::XOrIOp>(loc_, held, context_.constantI64(-1)));
      auto setOp = builder_.create<scf::IfOp>(
          loc_, builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne, unset,
                                               context_.constantI64(0)));
      OpBuilder::InsertionGuard setting(builder_);
      builder_.setInsertionPointToStart(setOp.thenBlock());
      builder_.create<LLVM::AtomicRMWOp>(loc_, LLVM::AtomicBinOp::_or, at, answered,
                                         LLVM::AtomicOrdering::monotonic);
    }
    builder_.setInsertionPointToStart(privately.elseBlock());
  }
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
GroupSlot GroupEmitter::emitSharedSlotOf(ArrayRef<FieldValue> keys, Value &mask, Value &peers,
                                         Value &entry) {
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
  auto ifOp = builder_.create<scf::IfOp>(loc_, TypeRange{i64, i64}, leads, /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    Value cached;
    GroupSlot asked = slotOf(keys, &cached);
    Value index = builder_.create<arith::IndexCastOp>(loc_, i64, asked.index);
    builder_.create<scf::YieldOp>(
        loc_, ValueRange{builder_.create<arith::SelectOp>(loc_, asked.found, index, none), cached});
    builder_.setInsertionPointToStart(ifOp.elseBlock());
    builder_.create<scf::YieldOp>(loc_, ValueRange{none, none});
  }
  entry = ifOp.getResult(1);

  Value slot = shuffleFrom(mask, ifOp.getResult(0), lowest);
  Value found =
      builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sge, slot, context_.zeroOf(i64));
  return {builder_.create<arith::IndexCastOp>(loc_, builder_.getIndexType(), slot), found};
}

//===----------------------------------------------------------------------===//
// The block's cache of slots
//
// Few groups and many rows is a table whose every row walks the runtime's
// probe to a slot a hundred rows of the block have found already. So a
// block keeps, in shared memory, the slots its lanes have found by the
// words of their keys, and a row whose keys it has skips the table.
//
// An entry is written once, by the lane that takes it, and never again:
// empty, being written, then ready for the rest of the launch. The lane
// that writes it got the slot from the table, so it saw the slot filled
// in; it publishes the entry with a release, and a lane reading it ready
// with an acquire sees what that lane saw. Both at the scope of the block,
// which is all that shares the entry, and costs nothing like the device's.
//===----------------------------------------------------------------------===//

namespace {

constexpr int64_t slotCacheEntryBits = 7;
constexpr int64_t slotCacheEntries = int64_t{1} << slotCacheEntryBits;
constexpr int64_t slotCacheMostWords = 8;
constexpr int64_t cacheTotalsMostWords = 16;
constexpr int32_t slotCacheEmpty = 0;
constexpr int32_t slotCacheWriting = 1;
constexpr int32_t slotCacheReady = 2;
constexpr unsigned sharedAddressSpace = 3;
constexpr StringLiteral blockScope = "block";

} // namespace

GroupSlot GroupEmitter::slotOf(ArrayRef<FieldValue> keys, Value *entry) {
  if (cacheWords_)
    return emitCachedSlotOf(keys, entry);
  if (entry)
    *entry = context_.constantI64(-1);
  return slots_->emitSlotOf(keys);
}

void GroupEmitter::prepareSlotCache() {
  // A word a string, beside its length, and a word or two a number; and
  // one more for which keys are NULL.
  int64_t words = 1;
  for (int32_t key = 0; key < keyColumns(); ++key) {
    Type payload = context_.payloadType(outputFieldTypes_[key]);
    if (isa<LLVM::LLVMStructType>(payload))
      words += 2;
    else if (auto integer = dyn_cast<IntegerType>(payload))
      words += (integer.getWidth() + 63) / 64;
    else if (auto floating = dyn_cast<FloatType>(payload); floating && floating.getWidth() <= 64)
      words += 1;
    else
      return;
  }
  if (words > slotCacheMostWords)
    return;
  cacheWords_ = words;

  MLIRContext *mlirContext = builder_.getContext();
  Type i32 = builder_.getI32Type();
  Type i64 = builder_.getI64Type();
  Operation *symbolTableOp =
      SymbolTable::getNearestSymbolTable(builder_.getInsertionBlock()->getParentOp());
  auto global = [&](StringRef name, Type element, int64_t count) -> Value {
    auto globalOp = SymbolTable::lookupSymbolIn(symbolTableOp, name);
    if (!globalOp) {
      OpBuilder::InsertionGuard guard(builder_);
      builder_.setInsertionPointToStart(&symbolTableOp->getRegion(0).front());
      globalOp = builder_.create<LLVM::GlobalOp>(
          loc_, LLVM::LLVMArrayType::get(element, count), /*isConstant=*/false,
          LLVM::Linkage::Internal, name, Attribute(), /*alignment=*/8, sharedAddressSpace);
    }
    return builder_.create<LLVM::AddressOfOp>(loc_, cast<LLVM::GlobalOp>(globalOp));
  };
  cacheStates_ = global("meld_slot_cache_states", i32, slotCacheEntries);
  cacheSlots_ = global("meld_slot_cache_slots", i64, slotCacheEntries);
  cacheKeys_ =
      global(("meld_slot_cache_keys_" + Twine(words)).str(), i64, slotCacheEntries * words);
  prepareCacheTotals();

  // Shared memory arrives holding whatever the last block left, so every
  // entry starts empty, and no lane reads one before all of them are.
  Type index = builder_.getIndexType();
  auto asIndex = [&](Value value) {
    return builder_.create<arith::IndexCastUIOp>(loc_, index, value);
  };
  auto forOp =
      builder_.create<scf::ForOp>(loc_, asIndex(builder_.create<NVVM::ThreadIdXOp>(loc_, i32)),
                                  context_.constantIndex(slotCacheEntries),
                                  asIndex(builder_.create<NVVM::BlockDimXOp>(loc_, i32)));
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(forOp.getBody());
    Value at = builder_.create<arith::IndexCastOp>(loc_, i64, forOp.getInductionVar());
    Value state = builder_.create<LLVM::GEPOp>(
        loc_, LLVM::LLVMPointerType::get(mlirContext, sharedAddressSpace), i32, cacheStates_,
        ValueRange{at});
    builder_.create<LLVM::StoreOp>(
        loc_, context_.constantOf(builder_.getI32IntegerAttr(slotCacheEmpty)), state);
  }
  builder_.create<NVVM::Barrier0Op>(loc_);
}

Value GroupEmitter::stringWord(Value view) {
  Type i8 = builder_.getI8Type();
  Type i64 = builder_.getI64Type();
  Type index = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Value bytes = builder_.create<LLVM::ExtractValueOp>(loc_, view, ArrayRef<int64_t>{0});
  Value length = builder_.create<LLVM::ExtractValueOp>(loc_, view, ArrayRef<int64_t>{1});
  if (length.getType() != i64)
    length = builder_.create<arith::ExtUIOp>(loc_, i64, length);
  Value eight = context_.constantI64(8);
  Value read = builder_.create<arith::MinUIOp>(loc_, length, eight);
  auto forOp = builder_.create<scf::ForOp>(
      loc_, context_.constantIndex(0), builder_.create<arith::IndexCastUIOp>(loc_, index, read),
      context_.constantIndex(1), ValueRange{context_.constantI64(0)});
  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(forOp.getBody());
  Value at = builder_.create<arith::IndexCastUIOp>(loc_, i64, forOp.getInductionVar());
  Value byte = builder_.create<LLVM::LoadOp>(
      loc_, i8, builder_.create<LLVM::GEPOp>(loc_, pointer, i8, bytes, ValueRange{at}));
  Value shifted =
      builder_.create<arith::ShLIOp>(loc_, builder_.create<arith::ExtUIOp>(loc_, i64, byte),
                                     builder_.create<arith::MulIOp>(loc_, at, eight));
  builder_.create<scf::YieldOp>(
      loc_, ValueRange{builder_.create<arith::OrIOp>(loc_, forOp.getRegionIterArg(0), shifted)});
  return forOp.getResult(0);
}

std::optional<SmallVector<Value>> GroupEmitter::cacheWordsOf(ArrayRef<FieldValue> keys,
                                                             Value &cacheable) {
  Type i64 = builder_.getI64Type();
  Value zero = context_.constantI64(0);
  SmallVector<Value> words;
  Value nulls = zero;
  cacheable = context_.constantTrue();
  for (auto [position, key] : llvm::enumerate(keys)) {
    // A NULL's payload is whatever the row held, so it is not compared: a
    // NULL's words are zero and its bit in the last word says it is one.
    auto unlessNull = [&](Value word) {
      return key.nullable() ? builder_.create<arith::SelectOp>(loc_, key.isNull, zero, word) : word;
    };
    Value payload = key.payload;
    if (isa<LLVM::LLVMStructType>(payload.getType())) {
      Value length = builder_.create<LLVM::ExtractValueOp>(loc_, payload, ArrayRef<int64_t>{1});
      if (length.getType() != i64)
        length = builder_.create<arith::ExtUIOp>(loc_, i64, length);
      Value fits = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ule, length,
                                                  context_.constantI64(8));
      if (key.nullable())
        fits = builder_.create<arith::OrIOp>(loc_, fits, key.isNull);
      cacheable = builder_.create<arith::AndIOp>(loc_, cacheable, fits);
      words.push_back(unlessNull(stringWord(payload)));
      words.push_back(unlessNull(length));
    } else if (payload.getType().isIntOrFloat()) {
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
        words.push_back(unlessNull(piece));
      }
    } else {
      return std::nullopt;
    }
    if (key.nullable())
      nulls = builder_.create<arith::OrIOp>(
          loc_, nulls,
          builder_.create<arith::ShLIOp>(loc_,
                                         builder_.create<arith::ExtUIOp>(loc_, i64, key.isNull),
                                         context_.constantI64(static_cast<int64_t>(position))));
  }
  words.push_back(nulls);
  if (static_cast<int64_t>(words.size()) != cacheWords_)
    return std::nullopt;
  return words;
}

GroupSlot GroupEmitter::emitCachedSlotOf(ArrayRef<FieldValue> keys, Value *entryOut) {
  Value cacheable;
  auto words = cacheWordsOf(keys, cacheable);
  if (!words) {
    if (entryOut)
      *entryOut = context_.constantI64(-1);
    return slots_->emitSlotOf(keys);
  }

  MLIRContext *mlirContext = builder_.getContext();
  Type i1 = builder_.getI1Type();
  Type i32 = builder_.getI32Type();
  Type i64 = builder_.getI64Type();
  Type index = builder_.getIndexType();
  Type shared = LLVM::LLVMPointerType::get(mlirContext, sharedAddressSpace);
  auto i32Constant = [&](int32_t value) {
    return context_.constantOf(builder_.getI32IntegerAttr(value));
  };

  // Which entry: the words mixed, and the top bits of the mix.
  Value hash = context_.constantI64(0);
  Value golden =
      context_.constantOf(builder_.getI64IntegerAttr(static_cast<int64_t>(0x9E3779B97F4A7C15ull)));
  for (Value word : *words)
    hash = builder_.create<arith::MulIOp>(loc_, builder_.create<arith::XOrIOp>(loc_, hash, word),
                                          golden);
  Value entry =
      builder_.create<arith::ShRUIOp>(loc_, hash, context_.constantI64(64 - slotCacheEntryBits));
  Value firstWord = builder_.create<arith::MulIOp>(loc_, entry, context_.constantI64(cacheWords_));
  auto wordAt = [&](int64_t word) -> Value {
    Value at = builder_.create<arith::AddIOp>(loc_, firstWord, context_.constantI64(word));
    return builder_.create<LLVM::GEPOp>(loc_, shared, i64, cacheKeys_, ValueRange{at});
  };
  Value statePointer =
      builder_.create<LLVM::GEPOp>(loc_, shared, i32, cacheStates_, ValueRange{entry});
  Value slotPointer =
      builder_.create<LLVM::GEPOp>(loc_, shared, i64, cacheSlots_, ValueRange{entry});

  Value state = builder_.create<LLVM::LoadOp>(
      loc_, i32, statePointer, /*alignment=*/4, /*isVolatile=*/false, /*isNonTemporal=*/false,
      /*isInvariant=*/false, /*isInvariantGroup=*/false, LLVM::AtomicOrdering::acquire, blockScope);
  Value ready = builder_.create<arith::AndIOp>(
      loc_, cacheable,
      builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq, state,
                                     i32Constant(slotCacheReady)));

  // An entry's words are only there to compare once it is ready.
  auto compare = builder_.create<scf::IfOp>(loc_, TypeRange{i1}, ready, /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(compare.thenBlock());
    Value same = context_.constantTrue();
    for (auto [at, word] : llvm::enumerate(*words)) {
      Value held = builder_.create<LLVM::LoadOp>(loc_, i64, wordAt(static_cast<int64_t>(at)));
      same = builder_.create<arith::AndIOp>(
          loc_, same, builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq, held, word));
    }
    builder_.create<scf::YieldOp>(loc_, ValueRange{same});
    builder_.setInsertionPointToStart(compare.elseBlock());
    builder_.create<scf::YieldOp>(loc_, ValueRange{context_.constantFalse()});
  }

  Value none = context_.constantI64(-1);
  auto lookup =
      builder_.create<scf::IfOp>(loc_, TypeRange{index, i1, i64}, compare.getResult(0), true);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(lookup.thenBlock());
    Value slot = builder_.create<LLVM::LoadOp>(loc_, i64, slotPointer);
    builder_.create<scf::YieldOp>(loc_,
                                  ValueRange{builder_.create<arith::IndexCastOp>(loc_, index, slot),
                                             context_.constantTrue(), entry});

    builder_.setInsertionPointToStart(lookup.elseBlock());
    GroupSlot asked = slots_->emitSlotOf(keys);

    // Only an empty entry is taken, and only by one lane: one that lost it,
    // or found it taken by other keys, leaves it be.
    Value learn = builder_.create<arith::AndIOp>(
        loc_, builder_.create<arith::AndIOp>(loc_, cacheable, asked.found),
        builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq, state,
                                       i32Constant(slotCacheEmpty)));
    auto learnOp = builder_.create<scf::IfOp>(loc_, TypeRange{i1}, learn, true);
    {
      OpBuilder::InsertionGuard learning(builder_);
      builder_.setInsertionPointToStart(learnOp.thenBlock());
      auto exchange = builder_.create<LLVM::AtomicCmpXchgOp>(
          loc_, statePointer, i32Constant(slotCacheEmpty), i32Constant(slotCacheWriting),
          LLVM::AtomicOrdering::monotonic, LLVM::AtomicOrdering::monotonic, blockScope);
      Value took = builder_.create<LLVM::ExtractValueOp>(loc_, exchange, ArrayRef<int64_t>{1});
      auto takeOp = builder_.create<scf::IfOp>(loc_, took);
      {
        OpBuilder::InsertionGuard taking(builder_);
        builder_.setInsertionPointToStart(takeOp.thenBlock());
        for (auto [at, word] : llvm::enumerate(*words))
          builder_.create<LLVM::StoreOp>(loc_, word, wordAt(static_cast<int64_t>(at)));
        builder_.create<LLVM::StoreOp>(
            loc_, builder_.create<arith::IndexCastOp>(loc_, i64, asked.index), slotPointer);
        // The totals start where the table's measures do, before any lane
        // can read the entry ready and fold into them.
        if (cacheTotals_) {
          for (auto [measure, identity] : llvm::enumerate(measureIdentities_))
            builder_.create<LLVM::StoreOp>(loc_, identity,
                                           cacheTotalAt(entry, static_cast<int64_t>(measure)));
          if (cachesAnswers_)
            builder_.create<LLVM::StoreOp>(
                loc_, context_.constantI64(0),
                cacheTotalAt(entry, static_cast<int64_t>(measureIdentities_.size())));
        }
        builder_.create<LLVM::StoreOp>(loc_, i32Constant(slotCacheReady), statePointer,
                                       /*alignment=*/4, /*isVolatile=*/false,
                                       /*isNonTemporal=*/false, /*isInvariantGroup=*/false,
                                       LLVM::AtomicOrdering::release, blockScope);
      }
      builder_.create<scf::YieldOp>(loc_, ValueRange{took});
      builder_.setInsertionPointToStart(learnOp.elseBlock());
      builder_.create<scf::YieldOp>(loc_, ValueRange{context_.constantFalse()});
    }
    builder_.create<scf::YieldOp>(loc_, ValueRange{asked.index, asked.found,
                                                   builder_.create<arith::SelectOp>(
                                                       loc_, learnOp.getResult(0), entry, none)});
  }
  if (entryOut)
    *entryOut = lookup.getResult(2);
  return {lookup.getResult(0), lookup.getResult(1)};
}

void GroupEmitter::prepareCacheTotals() {
  if (!warpFolds_)
    return;
  int64_t words = 0;
  for (const Accumulator &accumulator : aggregates_.accumulators()) {
    switch (*accumulator.fold->atomicFold(accumulator.payload)) {
    case LLVM::AtomicBinOp::add:
    case LLVM::AtomicBinOp::fadd:
    case LLVM::AtomicBinOp::min:
    case LLVM::AtomicBinOp::max:
    case LLVM::AtomicBinOp::umin:
    case LLVM::AtomicBinOp::umax:
      break;
    default:
      return;
    }
    unsigned bits = accumulator.payload.getIntOrFloatBitWidth();
    if (bits != 32 && bits != 64 && bits != 128)
      return;
    // A 128-bit total is two words, the first of them even.
    if (bits == 128)
      words += words % 2;
    totalOffsets_.push_back(words);
    words += bits == 128 ? 2 : 1;
  }
  cachesAnswers_ = llvm::any_of(ArrayRef(outputFieldTypes_).drop_front(keyColumns()),
                                [](Type type) { return isa<NullableType>(type); });
  if (cachesAnswers_)
    totalOffsets_.push_back(words++);
  if (words == 0 || words > cacheTotalsMostWords) {
    totalOffsets_.clear();
    cachesAnswers_ = false;
    return;
  }
  totalWords_ = words + words % 2;

  Operation *symbolTableOp =
      SymbolTable::getNearestSymbolTable(builder_.getInsertionBlock()->getParentOp());
  std::string name = ("meld_slot_cache_totals_" + Twine(totalWords_)).str();
  Type type = LLVM::LLVMArrayType::get(builder_.getI64Type(), slotCacheEntries * totalWords_);
  auto globalOp = SymbolTable::lookupSymbolIn(symbolTableOp, name);
  if (!globalOp) {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(&symbolTableOp->getRegion(0).front());
    globalOp = builder_.create<LLVM::GlobalOp>(loc_, type, /*isConstant=*/false,
                                               LLVM::Linkage::Internal, name, Attribute(),
                                               /*alignment=*/16, sharedAddressSpace);
  }
  cacheTotals_ = builder_.create<LLVM::AddressOfOp>(loc_, cast<LLVM::GlobalOp>(globalOp));
}

Value GroupEmitter::cacheTotalAt(Value entry, int64_t measure) {
  Value at = builder_.create<arith::AddIOp>(
      loc_, builder_.create<arith::MulIOp>(loc_, entry, context_.constantI64(totalWords_)),
      context_.constantI64(totalOffsets_[measure]));
  return builder_.create<LLVM::GEPOp>(
      loc_, LLVM::LLVMPointerType::get(builder_.getContext(), sharedAddressSpace),
      builder_.getI64Type(), cacheTotals_, ValueRange{at});
}

// Every lane of the block is done with its rows, so every entry's totals
// are the block's whole: each folds into its slot of the table once.
void GroupEmitter::finish() {
  if (!cacheTotals_)
    return;
  MLIRContext *mlirContext = builder_.getContext();
  Type i32 = builder_.getI32Type();
  Type i64 = builder_.getI64Type();
  Type index = builder_.getIndexType();
  Type shared = LLVM::LLVMPointerType::get(mlirContext, sharedAddressSpace);
  auto asIndex = [&](Value value) {
    return builder_.create<arith::IndexCastUIOp>(loc_, index, value);
  };

  builder_.create<NVVM::Barrier0Op>(loc_);
  auto forOp =
      builder_.create<scf::ForOp>(loc_, asIndex(builder_.create<NVVM::ThreadIdXOp>(loc_, i32)),
                                  context_.constantIndex(slotCacheEntries),
                                  asIndex(builder_.create<NVVM::BlockDimXOp>(loc_, i32)));
  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(forOp.getBody());
  Value entry = builder_.create<arith::IndexCastOp>(loc_, i64, forOp.getInductionVar());
  Value state = builder_.create<LLVM::LoadOp>(
      loc_, i32, builder_.create<LLVM::GEPOp>(loc_, shared, i32, cacheStates_, ValueRange{entry}));
  auto readyOp = builder_.create<scf::IfOp>(
      loc_, builder_.create<arith::CmpIOp>(
                loc_, arith::CmpIPredicate::eq, state,
                context_.constantOf(builder_.getI32IntegerAttr(slotCacheReady))));
  builder_.setInsertionPointToStart(readyOp.thenBlock());
  Value slot = builder_.create<arith::IndexCastOp>(
      loc_, index,
      builder_.create<LLVM::LoadOp>(
          loc_, i64,
          builder_.create<LLVM::GEPOp>(loc_, shared, i64, cacheSlots_, ValueRange{entry})));
  auto accumulators = aggregates_.accumulators();
  Value answered =
      cachesAnswers_
          ? builder_.create<LLVM::LoadOp>(
                loc_, i64, cacheTotalAt(entry, static_cast<int64_t>(accumulators.size())))
          : Value();
  for (auto [measure, accumulator] : llvm::enumerate(accumulators)) {
    EmitSite::Scope fold(context_, accumulator.name, accumulator.source);
    unsigned column = aggregates_.groupKeys() + measure;
    Value total = builder_.create<LLVM::LoadOp>(loc_, accumulator.payload,
                                                cacheTotalAt(entry, static_cast<int64_t>(measure)));
    builder_.create<func::CallOp>(loc_, foldGroupAtomicallyFunc(accumulator, /*nullable=*/false),
                                  ValueRange{outputTable_, context_.constantIndex(column), slot,
                                             total, context_.constantTrue(),
                                             context_.constantTrue()});
    if (!isa<NullableType>(outputFieldTypes_[column]))
      continue;
    Value bit = builder_.create<arith::TruncIOp>(
        loc_, builder_.getI1Type(),
        builder_.create<arith::ShRUIOp>(loc_, answered,
                                        context_.constantI64(static_cast<int64_t>(measure))));
    columns_.storeBit(columns_.validityPointer(outputTable_, context_.constantIndex(column)), slot,
                      bit);
  }
}
