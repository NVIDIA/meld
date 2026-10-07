//===- AggregateEmitter.cpp - What rows add up to ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "AggregateEmitter.h"

#include "meld/Runtime/GroupTable.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral foldPrefix = "meld_fold_";

/// What a fold is called, which is the bare name the measure arrived under.
StringRef aggregateKindName(AggregateKind kind) {
  switch (kind) {
  case AggregateKind::Sum:
    return "sum";
  case AggregateKind::Count:
    return "count";
  case AggregateKind::Min:
    return "min";
  case AggregateKind::Max:
    return "max";
  }
  llvm_unreachable("an unhandled aggregate kind");
}

} // namespace

//===----------------------------------------------------------------------===//
// What the plan asked for
//===----------------------------------------------------------------------===//

LogicalResult AggregateEmitter::collectAccumulators(AggregateOp aggregate) {
  aggregateOp_ = aggregate;

  auto keysYield = cast<YieldOp>(aggregate.getKeys().front().getTerminator());
  groupKeys_ = keysYield.getValues().size();

  // A row's keys are handed to the runtime as a word each, with the NULLs
  // among them in a word of bits, which is what sets the ceiling.
  if (groupKeys_ > static_cast<unsigned>(meldMaxGroupKeys))
    return aggregate.emitError() << "no lowering for a grouped aggregation of more than "
                                 << meldMaxGroupKeys << " keys";

  // The keys are the unit's first columns, in the order the group table
  // keeps them, and the measures write the columns after them.
  ArrayRef<Type> fieldTypes = aggregate.getResult().getType().getFieldTypes();
  unitFieldTypes_ = llvm::to_vector(fieldTypes.take_front(groupKeys_));

  auto measuresYield = cast<YieldOp>(aggregate.getMeasures().front().getTerminator());

  for (Value yielded : measuresYield.getValues()) {
    auto measureOp = cast<MeasureOp>(yielded.getDefiningOp());
    auto functionOp = context_.planSymbols().lookup<FunctionOp>(measureOp.getCallee());
    if (!functionOp)
      return measureOp.emitError() << "callee is not declared in this plan";

    StringRef key = functionOp.getName();
    StringRef name = key.take_front(key.find(':'));

    std::optional<MeasureFold> fold = measureFoldOf(key);
    if (!fold)
      return measureOp.emitError() << "no lowering for the aggregate function '" << key << "'";

    Type fieldType = measureOp.getResult().getType();
    Accumulator accumulator;
    accumulator.kind = fold->kind;
    accumulator.payload = context_.payloadType(fieldType);
    accumulator.hasArgument = !measureOp.getArguments().empty();

    if (measureOp.getInvocation() == AggregateInvocation::Distinct)
      return measureOp.emitError() << "no lowering for a distinct aggregate yet";

    if (accumulator.kind != AggregateKind::Count && !accumulator.hasArgument)
      return measureOp.emitError() << "'" << name << "' has nothing to aggregate";

    if (accumulator.kind != AggregateKind::Count &&
        context_.payloadType(measureOp.getArguments().front().getType()) != accumulator.payload)
      return measureOp.emitError()
             << "no lowering for '" << name << "' answering in a type other than its argument's";

    // Counting rows is the only aggregation that doesn't require numeric values.
    if (accumulator.kind != AggregateKind::Count) {
      Type argumentType = measureOp.getArguments().front().getType();
      if (auto nullableType = dyn_cast<NullableType>(argumentType))
        argumentType = nullableType.getValueType();
      if (isa<DictStringType>(argumentType))
        return measureOp.emitError()
               << "'" << name << "' over " << argumentType << " not supported yet";
    }

    // An average answers in the type of its values and adds them up in a
    // wider one, so the column it folds into is not the column it
    // answers from. Everything below is about the column, which is why
    // the widening comes before it and the checks above, which are about
    // what the plan asked for, come before the widening.
    Type columnType = fieldType;
    if (fold->averages) {
      std::optional<Type> sumType = averageSumType(fieldType);
      if (!sumType)
        return measureOp.emitError() << "no lowering for an average of " << fieldType;
      columnType = *sumType;
      accumulator.payload = context_.payloadType(columnType);

      // An average of no values is NULL and has no second answer to fall
      // back on. A sum of none can be handed back as the zero it started
      // from, which is what a sum answering in a type admitting no NULL
      // does; a quotient by a count of zero is not a number at all, so
      // there is nothing for this one to hand back. Substrait asks the
      // same, declaring every average it has nullable.
      if (!isa<NullableType>(fieldType))
        return measureOp.emitError()
               << "no lowering for an average answering in a type admitting no NULL";
    }

    // A group keeps its running total in the output column and the flag
    // saying whether it has seen a row in that column's validity bit, so
    // a measure that needs the flag needs a column with one. That is not
    // only where to put it: a group every row of which was NULL has no
    // total, and a column admitting no NULL cannot answer with one.
    if (grouped() && accumulator.tracksSeen() && !isa<NullableType>(columnType))
      return measureOp.emitError()
             << "no lowering for a grouped '" << name << "' answering in a type admitting no NULL";

    // A group's running total is written over at every row of the group,
    // and a boolean is a bit of a bitmap, which the unit can set and not
    // clear. Nothing Meld can add up answers in one anyway.
    if (grouped() && EmitContext::isBitPacked(accumulator.payload))
      return measureOp.emitError()
             << "no lowering for a grouped '" << name << "' answering in a boolean";

    // Every lane of a launch folds into one table, so a fold is one
    // atomic on the group's slot, and the narrowest a card has is a
    // 32-bit word.
    if (grouped() && context_.onGpu() && accumulator.payload.getIntOrFloatBitWidth() < 32)
      return measureOp.emitError() << "no lowering on a GPU for a grouped '" << name
                                   << "' answering in fewer than 32 bits";

    Value argument = accumulator.hasArgument ? measureOp.getArguments().front() : Value();
    addColumn(accumulator, columnType, argument);
    if (!fold->averages)
      continue;

    // An average is the sum just added and a count of the values that
    // went into it, which the answer divides one by the other once every
    // call is in. The unit folds the two side by side and says nothing
    // about their being a pair.
    Accumulator counted;
    counted.kind = AggregateKind::Count;
    counted.payload = builder_.getI64Type();
    counted.hasArgument = true;
    addColumn(counted, counted.payload, argument);
  }
  return success();
}

void AggregateEmitter::addColumn(const Accumulator &accumulator, Type fieldType, Value argument) {
  accumulators_.push_back(accumulator);
  unitFieldTypes_.push_back(fieldType);
  columnArguments_.push_back(argument);
}

//===----------------------------------------------------------------------===//
// Running values
//===----------------------------------------------------------------------===//

SmallVector<Value> AggregateEmitter::initialAccumulators() {
  SmallVector<Value> initial;
  for (const Accumulator &accumulator : accumulators_) {
    initial.push_back(context_.zeroOf(accumulator.payload));
    if (accumulator.tracksSeen())
      initial.push_back(context_.constantFalse());
  }
  return initial;
}

Value AggregateEmitter::identityOf(const Accumulator &accumulator) {
  Type payload = accumulator.payload;
  bool wantLeast = accumulator.kind == AggregateKind::Min;

  if (auto floatType = dyn_cast<FloatType>(payload)) {
    if (accumulator.kind != AggregateKind::Min && accumulator.kind != AggregateKind::Max)
      return context_.zeroOf(payload);
    return context_.constantOf(builder_.getFloatAttr(
        floatType, APFloat::getInf(floatType.getFloatSemantics(), /*Negative=*/!wantLeast)));
  }

  auto intType = cast<IntegerType>(payload);
  if (accumulator.kind != AggregateKind::Min && accumulator.kind != AggregateKind::Max)
    return context_.zeroOf(payload);
  APInt far = wantLeast ? APInt::getSignedMaxValue(intType.getWidth())
                        : APInt::getSignedMinValue(intType.getWidth());
  return context_.constantOf(builder_.getIntegerAttr(intType, far));
}

Value AggregateEmitter::measureCounts(const Accumulator &accumulator, FieldValue value) {
  // A NULL is not a value, so it changes nothing: not the running value, and
  // not whether one has been seen.
  if (!accumulator.hasArgument || !value.nullable())
    return context_.constantTrue();
  return context_.negate(value.isNull);
}

Value AggregateEmitter::measureHasAnswer(const Accumulator &accumulator, FieldValue value) {
  // A count of no values is zero rather than NULL, so a count has an
  // answer before it has seen anything and there is nothing for the bit to
  // say. Writing whether the row counted would say that a group every row
  // of which was NULL counted nothing, which is the answer zero and not
  // the absence of one.
  if (!accumulator.tracksSeen())
    return context_.constantTrue();
  return measureCounts(accumulator, value);
}

FieldValue AggregateEmitter::finishAccumulator(const Accumulator &accumulator, ValueRange state) {
  if (!accumulator.tracksSeen())
    return FieldValue{state[0], Value()};
  // SUM, MIN and MAX of no rows at all are NULL, not zero.
  return FieldValue{state[0], context_.negate(state[1])};
}

//===----------------------------------------------------------------------===//
// Folds
//===----------------------------------------------------------------------===//

SmallVector<Value> AggregateEmitter::foldAccumulator(const Accumulator &accumulator,
                                                     ValueRange state, FieldValue value) {
  SmallVector<Value> arguments{state[0]};
  if (accumulator.tracksSeen())
    arguments.push_back(state[1]);
  // A count has no value of its own to fold. It counts the rows it counts,
  // and whether this is one of them is the whole of what it needs.
  if (accumulator.kind != AggregateKind::Count)
    arguments.push_back(value.payload);
  arguments.push_back(measureCounts(accumulator, value));

  auto callOp = builder_.create<func::CallOp>(loc_, foldAccumulatorFunc(accumulator), arguments);
  return SmallVector<Value>(callOp.getResults());
}

// Resulting function signatures, the state the loop carries first and then
// what the row brings to it:
//   @meld_fold_min_f64(%arg0: f64, %arg1: i1, %arg2: f64, %arg3: i1) -> (f64, i1)
//   @meld_fold_count_i64(%arg0: i64, %arg1: i1) -> i64
//
// Whether the measure's argument admits NULL is not in the name because it
// is not in the fold: the caller has already come to whether the row
// counts, which is all the fold asks about it.
func::FuncOp AggregateEmitter::foldAccumulatorFunc(const Accumulator &accumulator) {
  Type payload = accumulator.payload;
  bool tracksSeen = accumulator.tracksSeen();

  std::string name = foldPrefix.str();
  name += aggregateKindName(accumulator.kind);
  name += "_";
  llvm::raw_string_ostream(name) << payload;

  Type i1 = builder_.getI1Type();

  // A measure that can see no rows at all carries a flag saying whether it
  // has, and answers with it; a count needs none, because a count of no
  // rows is zero and not NULL.
  SmallVector<Type> argumentTypes{payload};
  SmallVector<Type> resultTypes{payload};
  if (tracksSeen) {
    argumentTypes.push_back(i1);
    argumentTypes.push_back(payload);
    resultTypes.push_back(i1);
  }
  argumentTypes.push_back(i1);

  return context_.emitOrLookupFunc(
      name, builder_.getFunctionType(argumentTypes, resultTypes), [&](Block *entry) {
        Value running = entry->getArgument(0);
        Value seen = tracksSeen ? entry->getArgument(1) : Value();
        Value value = tracksSeen ? entry->getArgument(2) : Value();
        Value counts = entry->getArguments().back();

        Value candidate;
        switch (accumulator.kind) {
        case AggregateKind::Sum:
          candidate = isa<FloatType>(payload)
                          ? builder_.create<arith::AddFOp>(loc_, running, value).getResult()
                          : builder_.create<arith::AddIOp>(loc_, running, value).getResult();
          break;
        case AggregateKind::Count:
          candidate = builder_.create<arith::AddIOp>(loc_, running, context_.oneOf(payload));
          break;
        case AggregateKind::Min:
        case AggregateKind::Max: {
          bool wantMin = accumulator.kind == AggregateKind::Min;
          Value against =
              isa<FloatType>(payload)
                  ? (wantMin ? builder_.create<arith::MinimumFOp>(loc_, running, value).getResult()
                             : builder_.create<arith::MaximumFOp>(loc_, running, value).getResult())
                  : (wantMin ? builder_.create<arith::MinSIOp>(loc_, running, value).getResult()
                             : builder_.create<arith::MaxSIOp>(loc_, running, value).getResult());
          // The first value seen is the answer so far; there is nothing to compare
          // it against, and zero would be the wrong thing to compare it against.
          candidate = builder_.create<arith::SelectOp>(loc_, seen, against, value);
          break;
        }
        }

        SmallVector<Value> updated{
            builder_.create<arith::SelectOp>(loc_, counts, candidate, running)};
        if (tracksSeen)
          updated.push_back(builder_.create<arith::OrIOp>(loc_, seen, counts));

        builder_.create<func::ReturnOp>(loc_, updated);
      });
}

//===----------------------------------------------------------------------===//
// A row's contribution
//===----------------------------------------------------------------------===//

FailureOr<SmallVector<FieldValue>> AggregateEmitter::measureArguments(ArrayRef<FieldValue> row) {
  // The measures region computes what the measures are over, and the
  // measures themselves stand in it as the folds to perform.
  RowExpressionEmitter::Scope scope(expressions_);

  Block &block = aggregateOp_.getMeasures().front();
  for (auto [argument, input] : llvm::zip_equal(block.getArguments(), row))
    expressions_.bind(argument, input);

  for (Operation &op : block) {
    if (isa<YieldOp>(op))
      break;
    // A measure is the fold to perform rather than a value of the row, and
    // what it folds stands before it.
    if (isa<MeasureOp>(op))
      continue;
    FailureOr<FieldValue> value = expressions_.emitOp(&op);
    if (failed(value))
      return failure();
    expressions_.bind(op.getResult(0), *value);
  }

  // A column at a time rather than a measure at a time, because the two
  // part ways at an average: its sum and its count fold the one value.
  SmallVector<FieldValue> arguments;
  arguments.reserve(columnArguments_.size());
  for (auto [accumulator, argument] : llvm::zip_equal(accumulators_, columnArguments_))
    arguments.push_back(argument ? widenToColumn(accumulator, expressions_.lookup(argument))
                                 : FieldValue{});
  return arguments;
}

FieldValue AggregateEmitter::widenToColumn(const Accumulator &accumulator, FieldValue value) {
  // A count folds no value of its own, so it has none to widen: all it
  // asks of its argument is whether the row was NULL.
  if (accumulator.kind == AggregateKind::Count || value.payload.getType() == accumulator.payload)
    return value;

  // Widening and nothing else: an average is the only measure whose
  // column is not the type it answers in, and it adds up what it answers
  // in, so the type can only have grown.
  value.payload =
      isa<FloatType>(accumulator.payload)
          ? builder_.create<arith::ExtFOp>(loc_, accumulator.payload, value.payload).getResult()
          : builder_.create<arith::ExtSIOp>(loc_, accumulator.payload, value.payload).getResult();
  return value;
}

FailureOr<SmallVector<Value>> AggregateEmitter::updateAccumulators(ArrayRef<FieldValue> row,
                                                                   ValueRange carried) {
  FailureOr<SmallVector<FieldValue>> arguments = measureArguments(row);
  if (failed(arguments))
    return failure();

  SmallVector<Value> updated;
  unsigned position = 0;
  for (auto [accumulator, argument] : llvm::zip_equal(accumulators_, *arguments)) {
    unsigned width = accumulator.tracksSeen() ? 2 : 1;
    updated.append(foldAccumulator(accumulator, carried.slice(position, width), argument));
    position += width;
  }
  return updated;
}
