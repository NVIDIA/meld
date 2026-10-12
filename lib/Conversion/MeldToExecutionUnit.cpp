//===- MeldToExecutionUnit.cpp - Plans to callable code ---------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Turns a root into one function over rows. A scan, the filters above it and
// the projections above those become a single loop with no buffer between
// them: a row is read, tested and rewritten in registers, and only what
// comes out the far end is written to memory. An aggregation at the top of
// that is what the loop carries when it groups by nothing, and a call into
// the runtime when it groups: the table it builds is the same for every
// plan, so the unit only says what a row's keys and measures came to.
//
// That loop sits inside a second one, over the fragments the unit was
// handed, because an input table is rarely one record batch and a unit is
// given all the ones a device is to read rather than one at a time. Only
// the columns and the row count change from one fragment to the next, so
// the two loops carry the same state and the inner one is what it would
// have been over a single batch: where the next output row goes, or the
// running totals so far, passed from the end of one fragment to the start
// of the next.
//
// A projection above the aggregation is not a stage of that loop and is not
// lowered here at all. By the time it runs there are no rows left to run it
// over, and what it reads are not the measures but the running totals of
// one call, which the answer's measures are only the sum of. What such a
// projection may still do is choose which of the keys and measures the
// answer's columns are, in the order it asks for them: the unit writes the
// keys and the measures, and the choice is made where the answer is
// assembled.
//
// Leaving it until then is what makes it free, and it is free because the
// answer is columnar — a column is reached on its own, so putting the
// columns in another order moves no value. Were a unit ever to answer in
// rows, the same choice would be a pass over every one of them, and the
// permutation of the measures would be worth pushing down to where they
// are stored instead. Only that much of it would push down: a measure the
// answer drops is still a column a row is folded into, and one it repeats
// has two places to be.
//
// The values the plan was written with are not lowered into the loop at
// all: a unit is handed a buffer of its literals and loads each of them
// above the fragments. See `Execution/LiteralBuffer.h`.
//
// A sort at the top of a root is not lowered here either, and for the
// reason a unit exists at all: it streams one row at a time and holds
// only the one, where putting rows in order is a question about all of
// them — and its calls are independent, so no call could say where its
// rows go among another's. A fetch above a sort is the same answer, since
// which rows the first ones are is not settled until the last of them has
// been ordered. Both are a pass over the columns the calls left behind,
// done where the answer is assembled.
//
// An average is the one measure a unit is not asked for as written. It
// does not fold into itself — the average of two calls' averages is not
// the average of their rows — so what a unit folds is the sum and the
// count it is the quotient of, in two columns rather than one, and the
// division is left to the answer along with the choice above. That is the
// one place where a unit writes a column the plan never asked for, and
// `measureFoldOf` is where both ends agree on which one.
//
//===----------------------------------------------------------------------===//

#include "meld/Conversion/MeldToExecutionUnit.h"

#include "AggregateEmitter.h"
#include "ColumnAccess.h"
#include "EmitContext.h"
#include "GroupEmitter.h"
#include "RowExpressionEmitter.h"

#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/LiteralBuffer.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral claimRowName = "meld_claim_row";
constexpr StringLiteral threadRowsName = "meld_thread_rows";

/// Checks that `above`, the operations standing between an aggregation and
/// what the root yields, do no more than choose which of the aggregation's
/// columns the answer's are.
LogicalResult verifyAnswerIsChosen(ArrayRef<Operation *> above) {
  for (Operation *op : above) {
    auto projectOp = dyn_cast<ProjectOp>(op);
    if (!projectOp)
      return op->emitError() << "no lowering for this relational operation";
    if (!projectOp.getChosenFields())
      return projectOp.emitError() << "no lowering for a projection above an aggregation that "
                                      "computes a field: it may only reorder, drop and repeat "
                                      "the keys and the measures";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// UnitEmitter
//===----------------------------------------------------------------------===//

class UnitEmitter {
public:
  explicit UnitEmitter(EmitContext &context)
      : context_(context), columns_(context), expressions_(context),
        aggregates_(context, expressions_), groups_(context, columns_, expressions_, aggregates_),
        builder_(context.builder()), loc_(context.loc()) {}

  /// Emits the body of the unit computing `rootOp` at the builder's
  /// insertion point, reading the unit's parameters from `arguments`. An
  /// aggregating root leaves a row of running totals behind, one per CPU
  /// thread or GPU lane, which the runtime combines.
  LogicalResult emitRoot(RootOp rootOp, ValueRange arguments);

private:
  /// The rows this thread is to run of a fragment, given the `start` and
  /// `stride` the unit was called with.
  ///
  /// A CPU thread is told both outright. A GPU lane is told where in the
  /// grid it is instead, and the two compose rather than one replacing the
  /// other: the lane runs the rows `start + lane`, stepping by `stride`
  /// times the number of lanes. Calling a kernel with 0 and 1, which is
  /// what the runtime does, hands each lane its own rows.
  ///
  /// Neither depends on which fragment is being read, so this is asked
  /// once and the answer serves every one of them.
  std::pair<Value, Value> threadRows(Value start, Value stride);
  func::FuncOp threadRowsFunc();

  /// Which of the fragments the unit was handed belong to one input: the
  /// first of them, and the one past its last.
  ///
  /// They arrive as one array, an input's after the ones of the inputs
  /// before it, so an input is a run of that array: it starts where the
  /// counts before it add up to. Asked once per input, above the loops
  /// that read it.
  struct InputFragments {
    Value first;
    Value limit;
  };
  InputFragments fragmentsOf(Value fragmentCounts, unsigned input);

  /// The `which`th of an array of counts the unit was handed. How many
  /// rows a fragment holds is one, since nothing about its buffers says
  /// how far they run, and how many fragments an input was given is the
  /// other.
  Value loadCount(Value counts, Value which);

  /// The index of the output row this thread may write, and a claim on it.
  ///
  /// One CPU thread owns its output buffer, so the loop carries where the
  /// next row goes and this is not used. On a GPU every lane writes to the
  /// same buffer, and the count of rows written is also the claim on the
  /// next one: bumping it atomically both reserves a row and keeps the
  /// count. Nothing orders the lanes, so nothing orders the rows.
  Value claimOutputRow();
  func::FuncOp claimOutputRowFunc();

  /// The chain of relational operations between a root's scan and what it
  /// yields, scan first, with any aggregation at the top left out of it and
  /// put in `aggregateOp` instead.
  FailureOr<SmallVector<Operation *>> collectPipeline(RootOp rootOp);

  /// Emits the pipeline from `stage` onwards for one row, and returns the
  /// state the loop carries on to the next row. A filter that drops a row
  /// returns the state it was given, untouched.
  FailureOr<SmallVector<Value>> emitStage(ArrayRef<Operation *> pipeline, size_t stage,
                                          ArrayRef<FieldValue> row, ValueRange carried);

  /// Writes the row of running totals this thread arrived at.
  void storeAggregate(ValueRange carried);

  EmitContext &context_;
  ColumnAccess columns_;
  RowExpressionEmitter expressions_;
  AggregateEmitter aggregates_;
  GroupEmitter groups_;

  /// The two the body of a unit reaches for at every step, aliasing the
  /// context's own. The location is a reference because it moves: a shared
  /// function is built under its own, and this has to follow.
  OpBuilder &builder_;
  Location &loc_;

  Value outputTable_;
  Value outputRowsPointer_;
  Value statusPointer_;
  SmallVector<Type> outputFieldTypes_;

  /// Null unless the root aggregates, in which case the loop carries
  /// running totals rather than writing a row per row.
  AggregateOp aggregateOp_;
};

//===----------------------------------------------------------------------===//
// Which rows a thread runs, and where it puts them
//===----------------------------------------------------------------------===//

std::pair<Value, Value> UnitEmitter::threadRows(Value start, Value stride) {
  if (!context_.onGpu())
    return {start, stride};

  auto callOp = builder_.create<func::CallOp>(loc_, threadRowsFunc(), ValueRange{start, stride});
  return {callOp.getResult(0), callOp.getResult(1)};
}

// Resulting function signature: @meld_thread_rows(%arg0: i64, %arg1: i64) -> (i64, i64)
func::FuncOp UnitEmitter::threadRowsFunc() {
  Type i32 = builder_.getI32Type();
  Type i64 = builder_.getI64Type();
  return context_.emitOrLookupFunc(
      threadRowsName, builder_.getFunctionType({i64, i64}, {i64, i64}), [&](Block *entry) {
        Value start = entry->getArgument(0);
        Value stride = entry->getArgument(1);
        auto widen = [&](Value value) -> Value {
          return builder_.create<arith::ExtUIOp>(loc_, i64, value);
        };

        Value lane = builder_.create<arith::AddIOp>(
            loc_, widen(builder_.create<NVVM::ThreadIdXOp>(loc_, i32)),
            builder_.create<arith::MulIOp>(loc_,
                                           widen(builder_.create<NVVM::BlockIdXOp>(loc_, i32)),
                                           widen(builder_.create<NVVM::BlockDimXOp>(loc_, i32))));
        Value lanes = builder_.create<arith::MulIOp>(
            loc_, widen(builder_.create<NVVM::GridDimXOp>(loc_, i32)),
            widen(builder_.create<NVVM::BlockDimXOp>(loc_, i32)));

        Value firstRow = builder_.create<arith::AddIOp>(loc_, start, lane);
        Value rowStride = builder_.create<arith::MulIOp>(loc_, stride, lanes);

        builder_.create<func::ReturnOp>(loc_, ValueRange{firstRow, rowStride});
      });
}

Value UnitEmitter::loadCount(Value counts, Value which) {
  Type i64 = builder_.getI64Type();
  Value slot = builder_.create<LLVM::GEPOp>(loc_, LLVM::LLVMPointerType::get(builder_.getContext()),
                                            i64, counts, ValueRange{context_.asOffset(which)});
  return builder_.create<LLVM::LoadOp>(loc_, i64, slot);
}

UnitEmitter::InputFragments UnitEmitter::fragmentsOf(Value fragmentCounts, unsigned input) {
  Type index = builder_.getIndexType();
  SmallVector<Value> counts;
  for (unsigned which = 0; which <= input; ++which)
    counts.push_back(builder_.create<arith::IndexCastOp>(
        loc_, index, loadCount(fragmentCounts, context_.constantIndex(which))));

  auto sumOf = [&](ArrayRef<Value> terms) -> Value {
    if (terms.empty())
      return context_.constantIndex(0);
    Value total = terms.front();
    for (Value term : terms.drop_front())
      total = builder_.create<arith::AddIOp>(loc_, total, term);
    return total;
  };
  return {sumOf(ArrayRef(counts).drop_back()), sumOf(counts)};
}

Value UnitEmitter::claimOutputRow() {
  return builder_.create<func::CallOp>(loc_, claimOutputRowFunc(), ValueRange{outputRowsPointer_})
      .getResult(0);
}

// Resulting function signature: @meld_claim_row(%arg0: !llvm.ptr) -> index
func::FuncOp UnitEmitter::claimOutputRowFunc() {
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      claimRowName, builder_.getFunctionType({pointer}, {indexType}), [&](Block *entry) {
        Value claimed = builder_.create<LLVM::AtomicRMWOp>(
            loc_, LLVM::AtomicBinOp::add, entry->getArgument(0), context_.constantI64(1),
            LLVM::AtomicOrdering::monotonic);
        Value row = builder_.create<arith::IndexCastOp>(loc_, indexType, claimed);

        builder_.create<func::ReturnOp>(loc_, row);
      });
}

//===----------------------------------------------------------------------===//
// The pipeline
//===----------------------------------------------------------------------===//

FailureOr<SmallVector<Operation *>> UnitEmitter::collectPipeline(RootOp rootOp) {
  SmallVector<Operation *> pipeline;

  // The ordering a root ends in is not part of its unit: putting rows in
  // order needs them all at once, and a unit sees one row at a time and
  // only the fragments it was handed. So a unit computes the rows under
  // the ordering, and the runtime orders what every call left behind —
  // which is also why the unit's output type is the ordering's, the two
  // being the same relation: neither a sort nor a fetch touches a field.
  Value relation = rootOrderingOf(rootOp).rows;
  while (Operation *definingOp = relation.getDefiningOp()) {
    if (isa<NamedTableOp>(definingOp)) {
      pipeline.push_back(definingOp);
      std::reverse(pipeline.begin(), pipeline.end());
      return pipeline;
    }
    if (auto filterOp = dyn_cast<FilterOp>(definingOp)) {
      pipeline.push_back(definingOp);
      relation = filterOp.getInput();
      continue;
    }
    if (auto projectOp = dyn_cast<ProjectOp>(definingOp)) {
      pipeline.push_back(definingOp);
      relation = projectOp.getInput();
      continue;
    }
    // An aggregation ends the pipeline: it is not a stage a row passes
    // through but what the rows add up to, and the loop carries it. What
    // was collected above it is no stage either — there is no row left
    // for it to run over — so it has to be a choice among the
    // aggregation's columns, which the unit does nothing about. A second
    // aggregation is a second loop, so only the one nearest the yield is
    // this unit's.
    if (auto found = dyn_cast<AggregateOp>(definingOp); found && !aggregateOp_) {
      if (failed(verifyAnswerIsChosen(pipeline)))
        return failure();
      pipeline.clear();
      aggregateOp_ = found;
      relation = found.getInput();
      continue;
    }
    return definingOp->emitError() << "no lowering for this relational operation";
  }
  return rootOp.emitError() << "the root does not read a table";
}

FailureOr<SmallVector<Value>> UnitEmitter::emitStage(ArrayRef<Operation *> pipeline, size_t stage,
                                                     ArrayRef<FieldValue> row, ValueRange carried) {
  if (stage == pipeline.size()) {
    if (aggregateOp_) {
      if (!aggregates_.grouped())
        return aggregates_.updateAccumulators(row, carried);
      // The table holds what a grouped aggregation has worked out so far,
      // so the loop has nothing to carry from one row to the next.
      if (failed(groups_.emitUpdate(aggregateOp_, row)))
        return failure();
      return SmallVector<Value>{};
    }

    // On a GPU the row is claimed here and the loop carries nothing; on the
    // CPU it is what the loop carries, and carrying the next one on is how
    // a kept row is told from a dropped one.
    Value outputRow = context_.onGpu() ? claimOutputRow() : carried.front();
    for (auto [column, fieldType] : llvm::enumerate(outputFieldTypes_))
      columns_.storeField(outputTable_, column, fieldType, outputRow, row[column]);
    if (context_.onGpu())
      return SmallVector<Value>{};
    return SmallVector<Value>{
        builder_.create<arith::AddIOp>(loc_, outputRow, context_.constantIndex(1))};
  }

  if (auto projectOp = dyn_cast<ProjectOp>(pipeline[stage])) {
    FailureOr<SmallVector<FieldValue>> projected =
        expressions_.emitRegion(projectOp.getExpressions(), row);
    if (failed(projected))
      return failure();
    return emitStage(pipeline, stage + 1, *projected, carried);
  }

  auto filterOp = cast<FilterOp>(pipeline[stage]);
  FailureOr<FieldValue> condition = expressions_.emitScalarRegion(filterOp.getCondition(), row);
  if (failed(condition))
    return failure();

  // A row is kept when the condition is true, so a NULL condition drops it.
  // Dropping it means carrying the state on unchanged.
  auto ifOp =
      builder_.create<scf::IfOp>(loc_, carried.getTypes(), expressions_.trueAndNotNull(*condition),
                                 /*withElseRegion=*/true);
  bool ok = true;
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    FailureOr<SmallVector<Value>> advanced = emitStage(pipeline, stage + 1, row, carried);
    if (failed(advanced))
      ok = false;
    else
      context_.yieldState(*advanced);

    builder_.setInsertionPointToStart(ifOp.elseBlock());
    context_.yieldState(carried);
  }
  if (!ok)
    return failure();
  return SmallVector<Value>(ifOp.getResults());
}

//===----------------------------------------------------------------------===//
// Aggregation
//===----------------------------------------------------------------------===//

void UnitEmitter::storeAggregate(ValueRange carried) {
  // Every GPU lane arrives at running totals of its own and leaves them as
  // a row, exactly as every CPU call does. The runtime folds all of those
  // rows into the one the plan asked for, however many threads left them.
  Value row = context_.onGpu() ? claimOutputRow() : context_.constantIndex(0);
  unsigned position = 0;
  for (auto [column, accumulator] : llvm::enumerate(aggregates_.accumulators())) {
    unsigned width = accumulator.tracksSeen() ? 2 : 1;
    columns_.storeField(outputTable_, column, outputFieldTypes_[column], row,
                        aggregates_.finishAccumulator(accumulator, carried.slice(position, width)));
    position += width;
  }
  if (!context_.onGpu())
    builder_.create<LLVM::StoreOp>(loc_, context_.constantI64(1), outputRowsPointer_);
}

//===----------------------------------------------------------------------===//
// Whole units
//===----------------------------------------------------------------------===//

LogicalResult UnitEmitter::emitRoot(RootOp rootOp, ValueRange arguments) {
  FailureOr<SmallVector<Operation *>> pipeline = collectPipeline(rootOp);
  if (failed(pipeline))
    return failure();

  auto scanOp = cast<NamedTableOp>(pipeline->front());
  ArrayRef<Type> inputFieldTypes = scanOp.getResult().getType().getFieldTypes();

  if (aggregateOp_ && failed(aggregates_.collectAccumulators(aggregateOp_)))
    return failure();

  // What a unit writes is what it computes, which is not always what the
  // root answers with: an aggregation's keys and measures are written in
  // the order the group table keeps them in, an average is written as the
  // sum and the count it is the quotient of, and a projection above it
  // choosing among the columns is answered elsewhere. So the columns are
  // the aggregation's to describe, and it has just been read.
  outputFieldTypes_ = llvm::to_vector(aggregateOp_ ? aggregates_.unitFieldTypes()
                                                   : rootOp.getRelationType().getFieldTypes());

  Value start = arguments[0], stride = arguments[1], fragmentCounts = arguments[2];
  context_.setLiteralsBuffer(arguments[3]);
  Value inputs = arguments[4];
  Value inputRows = arguments[5];
  outputTable_ = arguments[6];
  outputRowsPointer_ = arguments[7];
  statusPointer_ = arguments[8];

  // A grouped aggregation keeps its running totals in a table it builds in
  // the output buffers, which has to be laid out before any row claims a
  // slot in it. Once, above the fragments, so that a group met in two of
  // them is one group of one table.
  if (aggregates_.grouped())
    groups_.prepare(outputTable_, outputFieldTypes_, statusPointer_);

  Type index = builder_.getIndexType();
  auto [firstRow, rowStride] = threadRows(start, stride);
  Value lower = builder_.create<arith::IndexCastOp>(loc_, index, firstRow);
  Value step = builder_.create<arith::IndexCastOp>(loc_, index, rowStride);

  // What the loops carry is the running totals, or where the next row
  // goes, or nothing at all: nothing on a GPU, because a lane claims each
  // row as it writes it, and nothing when the aggregation groups, because
  // the table is where the totals are. Either way a filter that drops a
  // row passes the state on untouched.
  //
  // Both loops carry it: a fragment picks up where the one before it left
  // off, so rows keep landing after the rows before them and running
  // totals keep adding up.
  SmallVector<Value> initial;
  if (aggregateOp_ && !aggregates_.grouped())
    initial = aggregates_.initialAccumulators();
  else if (!aggregateOp_ && !context_.onGpu())
    initial = SmallVector<Value>{context_.constantIndex(0)};

  // Whether a lane ran any row at all decides whether it writes its
  // totals, and the row count that answers it is now loop-local. So the
  // answer leaves the loop as carried state instead: one flag past the
  // totals, true if any fragment gave the lane a row.
  bool tracksRows = aggregateOp_ && !aggregates_.grouped() && context_.onGpu();
  if (tracksRows)
    initial.push_back(context_.constantFalse());

  // The scan's own fragments, which are a run of the ones the unit was
  // handed rather than all of them once a join reads a second table.
  InputFragments scanned = fragmentsOf(fragmentCounts, /*input=*/0);
  auto fragmentLoop = builder_.create<scf::ForOp>(loc_, scanned.first, scanned.limit,
                                                  context_.constantIndex(1), initial);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(fragmentLoop.getBody());
    Value fragment = fragmentLoop.getInductionVar();

    // A fragment is its own columns and its own row count, and nothing
    // else about it differs: the row loop is unchanged.
    Value inputTable = columns_.loadBufferPointer(inputs, fragment);
    Value upper = builder_.create<arith::IndexCastOp>(loc_, index, loadCount(inputRows, fragment));

    ValueRange carried = fragmentLoop.getRegionIterArgs();
    Value metRows = tracksRows ? carried.back() : Value();
    if (tracksRows)
      carried = carried.drop_back();

    auto rowLoop = builder_.create<scf::ForOp>(loc_, lower, upper, step, carried);
    {
      OpBuilder::InsertionGuard rowGuard(builder_);
      builder_.setInsertionPointToStart(rowLoop.getBody());
      Value row = rowLoop.getInductionVar();

      SmallVector<FieldValue> scanned;
      for (auto [column, fieldType] : llvm::enumerate(inputFieldTypes))
        scanned.push_back(columns_.loadField(inputTable, column, fieldType, row));

      FailureOr<SmallVector<Value>> advanced =
          emitStage(*pipeline, 1, scanned, rowLoop.getRegionIterArgs());
      if (failed(advanced))
        return failure();
      context_.yieldState(*advanced);
    }

    SmallVector<Value> advanced(rowLoop.getResults());
    if (tracksRows) {
      Value hasRows = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::slt, lower, upper);
      advanced.push_back(builder_.create<arith::OrIOp>(loc_, metRows, hasRows));
    }
    context_.yieldState(advanced);
  }

  ValueRange results = fragmentLoop.getResults();

  if (aggregateOp_) {
    // A unit that groups leaves its table as it stands, and says nothing
    // about how many rows it answers with. Squeezing the groups down to
    // the front of the columns is one pass over the whole table that has
    // to happen exactly once per run of the unit, which is not what the
    // body of a unit is: a kernel's every lane runs it, and a CPU thread
    // runs it once per call. So the runtime is called around the unit
    // rather than from inside it.
    if (aggregates_.grouped())
      return success();

    // The totals are of every fragment, so they are written where the
    // fragments are done with rather than at the end of any one of them.
    if (!context_.onGpu()) {
      storeAggregate(results);
      return success();
    }

    // A lane with no rows to its name has nothing to contribute and says
    // so by writing nothing, which is also what keeps the number of rows
    // of running totals down to the number of rows there were. It is only
    // sound because the empty running value is the identity of every
    // combination: a sum of nothing adds nothing, a count of nothing
    // counts nothing.
    auto ifOp = builder_.create<scf::IfOp>(loc_, results.back());
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    storeAggregate(results.drop_back());
    return success();
  }

  // On a GPU the rows counted themselves as they were claimed.
  if (context_.onGpu())
    return success();

  Value written = builder_.create<arith::IndexCastOp>(loc_, builder_.getI64Type(), results.front());
  builder_.create<LLVM::StoreOp>(loc_, written, outputRowsPointer_);
  return success();
}

//===----------------------------------------------------------------------===//
// The pass
//===----------------------------------------------------------------------===//

struct ConvertMeldToExecutionUnitPass
    : public PassWrapper<ConvertMeldToExecutionUnitPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertMeldToExecutionUnitPass)

  ConvertMeldToExecutionUnitPass() = default;
  ConvertMeldToExecutionUnitPass(const ConvertMeldToExecutionUnitPass &other) : PassWrapper(other) {
    target = other.target;
    dictionaries = other.dictionaries;
  }
  ConvertMeldToExecutionUnitPass(UnitTarget target, const DictionaryMap *dictionaries)
      : dictionaries(dictionaries) {
    this->target = target;
  }

  StringRef getArgument() const final { return "meld-to-execution-unit"; }

  StringRef getDescription() const final {
    return "Compile each meld.root into the loop that computes it";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, func::FuncDialect, scf::SCFDialect, LLVM::LLVMDialect,
                    NVVM::NVVMDialect>();
  }

  Option<UnitTarget> target{
      *this, "target", llvm::cl::desc("The machine the units are to run on"),
      llvm::cl::init(UnitTarget::Cpu),
      llvm::cl::values(clEnumValN(UnitTarget::Cpu, "cpu", "One thread per call"),
                       clEnumValN(UnitTarget::Gpu, "gpu", "One GPU lane per stride"))};

  // Not an option: a dictionary is not something a command line can carry.
  // Run from `meld-opt`, the pass has none and a plan that needs one fails.
  const DictionaryMap *dictionaries = nullptr;

  void runOnOperation() final;
};

void ConvertMeldToExecutionUnitPass::runOnOperation() {
  ModuleOp module = getOperation();
  OpBuilder builder(module.getContext());

  Type i64 = builder.getI64Type();
  Type pointer = LLVM::LLVMPointerType::get(builder.getContext());
  FunctionType signature = builder.getFunctionType(
      {i64, i64, pointer, pointer, pointer, pointer, pointer, pointer, pointer}, {});

  SmallVector<Attribute> unitLiterals;

  unsigned unitIndex = 0;
  for (PlanOp planOp : llvm::to_vector(module.getOps<PlanOp>())) {
    SymbolTable planSymbols(planOp);

    for (RootOp rootOp : llvm::to_vector(planOp.getBody().getOps<RootOp>())) {
      builder.setInsertionPointToEnd(module.getBody());
      auto funcOp = builder.create<func::FuncOp>(
          rootOp.getLoc(), (executionUnitPrefix + Twine(unitIndex++)).str(), signature);
      Block *entry = funcOp.addEntryBlock();

      OpBuilder bodyBuilder(entry, entry->begin());
      EmitContext context(bodyBuilder, rootOp.getLoc(), module, planSymbols, target, dictionaries);
      UnitEmitter emitter(context);
      if (failed(emitter.emitRoot(rootOp, entry->getArguments())))
        return signalPassFailure();
      bodyBuilder.create<func::ReturnOp>(rootOp.getLoc());

      unitLiterals.push_back(builder.getArrayAttr(context.literals()));
    }

    planOp.erase();
  }

  // A plan with no values written into it says nothing, so a module
  // carrying the attribute is one where some unit reads a literal.
  if (llvm::any_of(unitLiterals,
                   [](Attribute literals) { return !cast<ArrayAttr>(literals).empty(); }))
    module->setAttr(unitLiteralsAttrName, builder.getArrayAttr(unitLiterals));
}

} // namespace

std::unique_ptr<Pass>
mlir::meld::createConvertMeldToExecutionUnitPass(UnitTarget target,
                                                 const DictionaryMap *dictionaries) {
  return std::make_unique<ConvertMeldToExecutionUnitPass>(target, dictionaries);
}
