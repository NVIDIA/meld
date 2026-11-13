//===- AggregateEmitter.cpp - What rows add up to ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "AggregateEmitter.h"

#include "meld/Conversion/MeasureLayout.h"
#include "meld/Runtime/GroupTable.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral foldPrefix = "meld_fold_";

} // namespace

//===----------------------------------------------------------------------===//
// What the plan asked for
//===----------------------------------------------------------------------===//

LogicalResult AggregateEmitter::collectAccumulators(AggregateOp aggregate) {
  aggregateOp_ = aggregate;

  auto keysYield = cast<YieldOp>(aggregate.getKeys().front().getTerminator());
  groupKeys_ = keysYield.getValues().size();

  // A row's keys are handed to the runtime with the NULLs among them in a
  // word of bits, a bit per key, which is what sets the ceiling.
  if (groupKeys_ > static_cast<unsigned>(meldMaxGroupKeys))
    return aggregate.emitError() << "no lowering for a grouped aggregation of more than "
                                 << meldMaxGroupKeys << " keys";

  // The keys are the unit's first columns, in the order the group table
  // keeps them, and the measures write the columns after them.
  auto fieldTypes = aggregate.getResult().getType().getFieldTypes();
  unitFieldTypes_ = llvm::to_vector(fieldTypes.take_front(groupKeys_));

  // A key is handed over as a word, or a string as its view.
  for (Type keyType : unitFieldTypes_)
    if (!isa<VarcharType>(valueTypeOf(keyType)) &&
        context_.payloadType(keyType).getIntOrFloatBitWidth() > 64)
      return aggregate.emitError()
             << "no lowering for a group key of " << keyType << ", which is wider than 64 bits";

  auto measuresYield = cast<YieldOp>(aggregate.getMeasures().front().getTerminator());

  for (auto [measure, yielded] : llvm::enumerate(measuresYield.getValues())) {
    auto measureOp = cast<MeasureOp>(yielded.getDefiningOp());
    auto functionOp = context_.planSymbols().lookup<FunctionOp>(measureOp.getCallee());
    if (!functionOp)
      return measureOp.emitError() << "callee is not declared in this plan";

    StringRef key = functionOp.getName();
    StringRef name = key.take_front(key.find(':'));

    auto columns = measureColumnsOf(measureOp, key);
    if (failed(columns))
      return failure();

    SmallVector<const AggregateFold *> folds;
    for (const MeasureColumn &column : *columns) {
      const AggregateFold *fold = aggregateFoldFor(column.fold);
      if (!fold)
        return measureOp.emitError() << "no lowering for the aggregate function '" << key << "'";
      folds.push_back(fold);
    }

    Type fieldType = measureOp.getResult().getType();
    bool hasArgument = !measureOp.getArguments().empty();

    if (measureOp.getInvocation() == AggregateInvocation::Distinct)
      return measureOp.emitError() << "no lowering for a distinct aggregate yet";

    // What the plan asked for, which is about the measure rather than
    // the columns it comes to: an average's sum is checked against the
    // type the average answers in and not the wider one it adds up in.
    if (folds.front()->foldsValue()) {
      if (!hasArgument)
        return measureOp.emitError() << "'" << name << "' has nothing to aggregate";

      // A sum of decimals answers in a decimal of the same scale and more
      // digits, 38 of them in DuckDB and Substrait both, and adds up in it.
      Type argumentType = measureOp.getArguments().front().getType();
      auto argumentDecimal = dyn_cast<DecimalType>(valueTypeOf(argumentType));
      auto fieldDecimal = dyn_cast<DecimalType>(valueTypeOf(fieldType));
      bool widenedSum = name == "sum" && argumentDecimal && fieldDecimal &&
                        argumentDecimal.getScale() == fieldDecimal.getScale() &&
                        argumentDecimal.getPrecision() <= fieldDecimal.getPrecision();
      // A sum of integers may add up in a wider integer, as Substrait's
      // `sum:i32` answers in an i64.
      auto argumentInteger = dyn_cast<IntegerType>(valueTypeOf(argumentType));
      auto fieldInteger = dyn_cast<IntegerType>(valueTypeOf(fieldType));
      widenedSum |= name == "sum" && argumentInteger && fieldInteger &&
                    argumentInteger.getWidth() >= 8 &&
                    argumentInteger.getWidth() <= fieldInteger.getWidth();
      // And an average of them answers in a float, as DuckDB's does.
      bool decimalAverage =
          name == "avg" && argumentDecimal && isa<FloatType>(valueTypeOf(fieldType));
      if (!widenedSum && !decimalAverage &&
          context_.payloadType(argumentType) != context_.payloadType(fieldType))
        return measureOp.emitError()
               << "no lowering for '" << name << "' answering in a type other than its argument's";

      // Counting rows is the only aggregation that doesn't require numeric values.
      if (isa<DictStringType>(valueTypeOf(argumentType)))
        return measureOp.emitError()
               << "'" << name << "' over " << valueTypeOf(argumentType) << " not supported yet";
    }

    Value argument = hasArgument ? measureOp.getArguments().front() : Value();
    for (auto [column, fold] : llvm::zip_equal(*columns, folds)) {
      Accumulator accumulator;
      accumulator.fold = fold;
      accumulator.payload = context_.payloadType(column.fieldType);
      accumulator.hasArgument = hasArgument;
      // A measure answering in more than one column, which is an average,
      // names each after what it folds: `avg.sum` and `avg.count`.
      accumulator.measure = measure;
      accumulator.part = columns->size() == 1 ? StringRef() : fold->name();
      accumulator.name =
          accumulator.part.empty() ? name.str() : (name + "." + accumulator.part).str();
      accumulator.source = measureOp.getLoc();

      // A group keeps its running total in the output column and the flag
      // saying whether it has seen a row in that column's validity bit, so
      // a measure that needs the flag needs a column with one. That is not
      // only where to put it: a group every row of which was NULL has no
      // total, and a column admitting no NULL cannot answer with one.
      if (grouped() && accumulator.tracksSeen() && !isa<NullableType>(column.fieldType))
        return measureOp.emitError() << "no lowering for a grouped '" << name
                                     << "' answering in a type admitting no NULL";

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

      // A sum is the one that splits into an atomic a word.
      if (grouped() && context_.onGpu() && accumulator.payload.getIntOrFloatBitWidth() > 64 &&
          fold->atomicFold(accumulator.payload) != LLVM::AtomicBinOp::add)
        return measureOp.emitError() << "no lowering on a GPU for a grouped '" << name
                                     << "' answering in more than 64 bits";

      if (grouped() && context_.onGpu() && !fold->atomicFold(accumulator.payload))
        return measureOp.emitError() << "no lowering on a GPU for a grouped '" << name
                                     << "', which does not fold with a single atomic";

      addColumn(accumulator, column.fieldType, argument);
    }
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
  return accumulator.fold->identity(context_, accumulator.payload);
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
  // The fold answers for one measure, so the call is named after it: what
  // comes out of a `sum(...)` is `%sum`, folding in `%sum.counts`, and back
  // through the chain to the measure in the plan. The function behind the
  // call serves every measure of the aggregate and type, and is named for
  // those instead.
  EmitSite::Scope fold(context_, accumulator.name, accumulator.source);

  SmallVector<Value> arguments{state[0]};
  if (accumulator.tracksSeen())
    arguments.push_back(state[1]);
  // A count has no value of its own to fold. It counts the rows it counts,
  // and whether this is one of them is the whole of what it needs.
  if (accumulator.foldsValue())
    arguments.push_back(value.payload);
  {
    EmitSite::Scope scope(context_, "counts");
    arguments.push_back(measureCounts(accumulator, value));
  }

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
  name += accumulator.fold->name();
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
        {
          EmitSite::Scope scope(context_, "candidate");
          candidate = accumulator.fold->emitFold(context_, running, value, seen);
        }

        SmallVector<Value> updated{
            builder_.create<arith::SelectOp>(loc_, counts, candidate, running)};
        if (tracksSeen) {
          EmitSite::Scope scope(context_, "seen");
          updated.push_back(builder_.create<arith::OrIOp>(loc_, seen, counts));
        }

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
    auto value = expressions_.emitOp(&op);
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
  if (!accumulator.foldsValue() || value.payload.getType() == accumulator.payload)
    return value;

  // Widening and nothing else: an average adds up in a type wider than it
  // answers in, and a sum of decimals answers in a wider decimal, so the
  // type can only have grown.
  value.payload =
      isa<FloatType>(accumulator.payload)
          ? builder_.create<arith::ExtFOp>(loc_, accumulator.payload, value.payload).getResult()
          : builder_.create<arith::ExtSIOp>(loc_, accumulator.payload, value.payload).getResult();
  return value;
}

FailureOr<SmallVector<Value>> AggregateEmitter::updateAccumulators(ArrayRef<FieldValue> row,
                                                                   ValueRange carried) {
  auto arguments = measureArguments(row);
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
