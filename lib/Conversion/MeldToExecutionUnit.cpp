//===- MeldToExecutionUnit.cpp - Plans to callable code ---------*- C++ -*-===//
//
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
// A join is two more of those loops, inside the ones reading the table it
// pairs with: the left's rows run once and the right's once per row of
// them, so the body sees every pair exactly once. That is the whole of a
// cross join, and the whole of an inner join too, the condition being a
// `meld.filter` above the pairing that fuses into the body as any other
// filter fuses into a scan's. Nothing in the generated code marks these
// loops as a join's — only the first table a root reads is fragmented
// between the calls of a unit, and every other goes to each call whole,
// because a row of it may pair with a row of any fragment of the first.
//
// Where the condition says the two sides have to agree on a key, the
// right's loops become one loop over the rows a table says could agree.
// `equiJoinsOf` reads a condition that way; `Runtime/JoinTable.h` is the
// table.
//
// So what a unit computes is a tree and not a chain, and `emitRelation`
// walks it: each stage is handed a row and what the rest of the unit is
// to do with it, which is what lets a stage answer with two rows where it
// was given one, or none, without the stages above it knowing.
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
// A scan's `codec.schemes` attribute names the `codec.scheme` of each
// encoded column; a row of one is decoded where it is read.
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
// `MeasureLayout.h` is where both ends agree on which one.
//
//===----------------------------------------------------------------------===//

#include "meld/Conversion/MeldToExecutionUnit.h"

#include "AggregateEmitter.h"
#include "ColumnAccess.h"
#include "EmitContext.h"
#include "GroupEmitter.h"
#include "RowExpressionEmitter.h"
#include "RowKeys.h"

#include "meld/Codec/Reader.h"
#include "meld/Dialect/Codec/IR/CodecDialect.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/LiteralBuffer.h"
#include "meld/Runtime/JoinTable.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral claimRowName = "meld_claim_row";
constexpr StringLiteral threadRowsName = "meld_thread_rows";
constexpr StringLiteral laneHasRowsName = "meld_lane_has_rows";
constexpr StringLiteral bucketRowName = "meld_bucket_row";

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

/// What the rest of a unit does with a row one of its stages produced:
/// runs over it, and answers with the state the loops around it carry on
/// to the next row. A row that is dropped is the state handed straight
/// back.
///
/// Every stage is written this way — it is handed a row and what to do
/// with it — so a stage that produces two rows where it was given one, or
/// none, is written without any of the stages above it knowing.
using RowSink =
    function_ref<FailureOr<SmallVector<Value>>(ArrayRef<FieldValue> row, ValueRange carried)>;

//===----------------------------------------------------------------------===//
// UnitEmitter
//===----------------------------------------------------------------------===//

class UnitEmitter {
public:
  explicit UnitEmitter(EmitContext &context)
      : context_(context), columns_(context), expressions_(context), keys_(context),
        aggregates_(context, expressions_),
        groups_(context, columns_, expressions_, aggregates_, keys_), builder_(context.builder()),
        loc_(context.loc()) {}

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

  /// Whether the lane running this unit has any row of the driving input
  /// to run at all.
  Value laneHasRows();
  func::FuncOp laneHasRowsFunc();

  /// The index of the output row this thread claimed, which is not always
  /// a row there is room for: see `emitAnswer`.
  ///
  /// One CPU thread owns its output buffer, so the loop carries where the
  /// next row goes and this is not used. On a GPU every lane writes to the
  /// same buffer, and the count of rows written is also the claim on the
  /// next one: bumping it atomically both reserves a row and keeps the
  /// count. Nothing orders the lanes, so nothing orders the rows.
  Value claimOutputRow();
  func::FuncOp claimOutputRowFunc();

  /// The relation a unit's loops compute: what the root yields, with any
  /// aggregation at the top of it taken out and put in `aggregateOp_`.
  FailureOr<Value> pipelineOf(RootOp rootOp);

  /// Emits the rows `relation` produces, runs `sink` over each of them,
  /// and answers with the state the loops it wrote carry out.
  FailureOr<SmallVector<Value>> emitRelation(Value relation, ValueRange carried, RowSink sink);

  /// An encoded column's scheme and first channel buffer, a string column's
  /// buffer of bytes, and no scheme for any column not encoded.
  struct ColumnReading {
    codec::SchemeOp scheme;
    int64_t firstBuffer = 0;
  };
  FailureOr<SmallVector<ColumnReading>> readingOf(NamedTableOp scanOp);

  /// Row `row` of every column of `scanOp`, from a fragment's `table`.
  SmallVector<FieldValue> loadScanned(NamedTableOp scanOp, Value table, Value row);

  /// What to call the `column`th field of `scanOp`, and the `field`th of
  /// the row the unit writes: the name the plan knows it by, under the
  /// table it comes from or under `out` for one going the other way. A
  /// measure answering in more than one column adds the `part` it is.
  static std::string inputFieldName(NamedTableOp scanOp, int64_t column);
  std::string outputFieldName(unsigned field, StringRef part = {});

  FailureOr<SmallVector<Value>> emitScan(NamedTableOp scanOp, ValueRange carried, RowSink sink);
  FailureOr<SmallVector<Value>> emitCrossJoin(CrossJoinOp joinOp, ValueRange carried, RowSink sink);

  /// The right's loops inside the left's, as a cross join's, carrying
  /// whether the condition held of any pair and whether it was NULL of
  /// any. What a left row answers with is decided past the right's loops
  /// from those two, and for a left join inside them too.
  FailureOr<SmallVector<Value>> emitJoin(JoinOp joinOp, ValueRange carried, RowSink sink);

  /// Runs `sink` over `row` where `condition` holds, and carries `carried`
  /// on where it does not.
  FailureOr<SmallVector<Value>> emitWhere(Value condition, ArrayRef<FieldValue> row,
                                          ValueRange carried, RowSink sink);

  /// What probing one join's table takes, worked out above the loops.
  struct Probe {
    const EquiJoin *join;

    /// The table, and where the build input's fragments begin, which a
    /// row id's fragment counts from.
    Value table;
    Value firstFragment;

    /// The row's keys for the runtime to read, and the count it answers
    /// through.
    Value keyWords;
    Value found;
  };

  void prepareProbes();

  /// None where `joinOp`, a filter or a `meld.join`, is not paired by key.
  const Probe *probeFor(Operation *joinOp) const;

  /// The pairs `probe`'s join makes, reached by key, keeping the contract
  /// `emitCrossJoin` keeps.
  FailureOr<SmallVector<Value>> emitHashJoin(const Probe &probe, ValueRange carried, RowSink sink);

  /// Runs `sink` over the bucket `probeRow` lands in.
  FailureOr<SmallVector<Value>> emitProbe(const Probe &probe, ArrayRef<FieldValue> probeRow,
                                          ValueRange carried, RowSink sink);

  /// Whether probing `probe`'s table of one key by `key` compared NULL
  /// with a row the table left out; see `meld_join_met_null`.
  Value metNull(const Probe &probe, FieldValue key);

  /// The `at`th row id of a bucket, as the fragment and row it names.
  std::pair<Value, Value> bucketRow(Value rowIds, Value at, Value firstFragment);
  func::FuncOp bucketRowFunc();

  /// Runs `sink` over `row` where `filterOp`'s condition holds of it.
  FailureOr<SmallVector<Value>> emitFiltered(FilterOp filterOp, ArrayRef<FieldValue> row,
                                             ValueRange carried, RowSink sink);

  /// What the unit does with a row that has come through every stage:
  /// writes it, or folds it into the running totals the loops carry, or
  /// into the group table.
  FailureOr<SmallVector<Value>> emitAnswer(ArrayRef<FieldValue> row, ValueRange carried);

  /// Writes the row of running totals this thread arrived at.
  void storeAggregate(ValueRange carried);

  EmitContext &context_;
  ColumnAccess columns_;
  RowExpressionEmitter expressions_;
  RowKeys keys_;
  AggregateEmitter aggregates_;
  GroupEmitter groups_;

  /// The two the body of a unit reaches for at every step, aliasing the
  /// context's own. The location is a reference because it moves: a shared
  /// function is built under its own, and this has to follow.
  OpBuilder &builder_;
  Location &loc_;

  /// What the unit was handed about the tables it reads, and which input
  /// each of its scans is among them; see `scansOf`.
  Value fragmentCounts_;
  Value inputs_;
  Value inputRows_;
  DenseMap<Operation *, unsigned> scanInputs_;
  DenseMap<Operation *, SmallVector<ColumnReading>> scanReadings_;

  /// The joins the unit pairs by key, found by the filter each one's
  /// condition lives in, or by the `meld.join`.
  SmallVector<EquiJoin> equiJoins_;
  Value joins_;
  SmallVector<Probe> probes_;
  DenseMap<Operation *, unsigned> joinProbes_;

  /// The rows of the driving input this call runs, which is the one
  /// place `start` and `stride` are read. Every other input is read
  /// whole by every call, a row of it pairing with any row of this one.
  Value firstDrivingRow_;
  Value drivingRowStride_;

  Value outputTable_;
  Value outputRowsPointer_;
  Value statusPointer_;

  /// The rows the output buffers hold, which is not the rows the unit
  /// goes on to count: see `emitAnswer`.
  Value outputCapacity_;
  SmallVector<Type> outputFieldTypes_;

  /// Null unless the root aggregates, in which case the loops carry
  /// running totals rather than writing a row per row.
  AggregateOp aggregateOp_;

  /// The root the unit computes, kept for the names it gives the fields
  /// coming out.
  RootOp rootOp_;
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
  // With lanes=external the program that links the unit provides
  // meld_thread_rows, so only a declaration is added here.
  if (context_.lanesAreExternal())
    return context_.declareOrLookupFunc(threadRowsName,
                                        builder_.getFunctionType({i64, i64}, {i64, i64}));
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

Value UnitEmitter::laneHasRows() {
  return builder_
      .create<func::CallOp>(loc_, laneHasRowsFunc(),
                            ValueRange{fragmentCounts_, inputRows_, firstDrivingRow_})
      .getResult(0);
}

// Resulting function signature:
//     @meld_lane_has_rows(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: index) -> i1
func::FuncOp UnitEmitter::laneHasRowsFunc() {
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Type index = builder_.getIndexType();
  Type i1 = builder_.getI1Type();
  return context_.emitOrLookupFunc(
      laneHasRowsName, builder_.getFunctionType({pointer, pointer, index}, {i1}),
      [&](Block *entry) {
        Value fragmentCounts = entry->getArgument(0);
        Value inputRows = entry->getArgument(1);
        Value firstRow = entry->getArgument(2);

        InputFragments driving = fragmentsOf(fragmentCounts, /*input=*/0);
        auto loop =
            builder_.create<scf::ForOp>(loc_, driving.first, driving.limit,
                                        context_.constantIndex(1), context_.constantFalse());
        {
          OpBuilder::InsertionGuard guard(builder_);
          builder_.setInsertionPointToStart(loop.getBody());

          Value rows = builder_.create<arith::IndexCastOp>(
              loc_, index, loadCount(inputRows, loop.getInductionVar()));
          Value here =
              builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::slt, firstRow, rows);
          context_.yieldState(
              builder_.create<arith::OrIOp>(loc_, loop.getRegionIterArgs().front(), here)
                  .getResult());
        }
        builder_.create<func::ReturnOp>(loc_, loop.getResult(0));
      });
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

FailureOr<Value> UnitEmitter::pipelineOf(RootOp rootOp) {
  // The ordering a root ends in is not part of its unit: putting rows in
  // order needs them all at once, and a unit sees one row at a time and
  // only the fragments it was handed. So a unit computes the rows under
  // the ordering, and the runtime orders what every call left behind —
  // which is also why the unit's output type is the ordering's, the two
  // being the same relation: neither a sort nor a fetch touches a field.
  Value yielded = rootOrderingOf(rootOp).rows;

  // An aggregation is not a stage a row passes through but what the rows
  // add up to, so it ends the pipeline and the loops carry it. Finding
  // it is a walk down the stages a row does pass through; a second one
  // below it is a second loop over rows that are no longer there, which
  // the walk below leaves to report.
  SmallVector<Operation *> above;
  for (Value relation = yielded; Operation *definingOp = relation.getDefiningOp();) {
    if (auto aggregateOp = dyn_cast<AggregateOp>(definingOp)) {
      // What was collected above it is no stage either — there is no row
      // left for it to run over — so it has to be a choice among the
      // aggregation's columns, which the unit does nothing about.
      if (failed(verifyAnswerIsChosen(above)))
        return failure();
      aggregateOp_ = aggregateOp;
      return aggregateOp.getInput();
    }
    if (!isa<FilterOp, ProjectOp>(definingOp))
      break;
    above.push_back(definingOp);
    relation = definingOp->getOperand(0);
  }
  return yielded;
}

FailureOr<SmallVector<Value>> UnitEmitter::emitAnswer(ArrayRef<FieldValue> row,
                                                      ValueRange carried) {
  if (aggregateOp_) {
    if (!aggregates_.grouped())
      return aggregates_.updateAccumulators(row, carried);
    // The table holds what a grouped aggregation has worked out so far,
    // so the loops have nothing to carry from one row to the next.
    if (failed(groups_.emitUpdate(aggregateOp_, row)))
      return failure();
    return SmallVector<Value>{};
  }

  // On a GPU the row is claimed here and the loops carry nothing; on the
  // CPU it is what they carry, and carrying the next one on is how a kept
  // row is told from a dropped one.
  Value outputRow = context_.onGpu() ? claimOutputRow() : carried.front();

  // Count even if there's no room for the row.
  Value within =
      builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ult, outputRow, outputCapacity_);
  auto ifOp = builder_.create<scf::IfOp>(loc_, within);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    for (auto [column, fieldType] : llvm::enumerate(outputFieldTypes_)) {
      // A field going out is named by the root rather than by the scan it
      // may have been read from, and under a different name: `out.cheap` is
      // written from what `lineitem.l_discount` was read into.
      EmitSite::Scope scope(context_, outputFieldName(column), rootOp_.getLoc());
      columns_.storeField(outputTable_, column, fieldType, outputRow, row[column]);
    }
  }

  if (context_.onGpu())
    return SmallVector<Value>{};
  return SmallVector<Value>{
      builder_.create<arith::AddIOp>(loc_, outputRow, context_.constantIndex(1))};
}

FailureOr<SmallVector<Value>> UnitEmitter::emitFiltered(FilterOp filterOp, ArrayRef<FieldValue> row,
                                                        ValueRange carried, RowSink sink) {
  auto condition = expressions_.emitScalarRegion(filterOp.getCondition(), row);
  if (failed(condition))
    return failure();

  // A row is kept when the condition is true, so a NULL condition drops it.
  return emitWhere(expressions_.trueAndNotNull(*condition), row, carried, sink);
}

FailureOr<SmallVector<Value>> UnitEmitter::emitWhere(Value condition, ArrayRef<FieldValue> row,
                                                     ValueRange carried, RowSink sink) {
  // Dropping a row means carrying the state on unchanged.
  auto ifOp = builder_.create<scf::IfOp>(loc_, carried.getTypes(), condition,
                                         /*withElseRegion=*/true);
  bool ok = true;
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    auto advanced = sink(row, carried);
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

FailureOr<SmallVector<UnitEmitter::ColumnReading>> UnitEmitter::readingOf(NamedTableOp scanOp) {
  auto fieldTypes = scanOp.getResult().getType().getFieldTypes();
  SmallVector<ColumnReading> readings(fieldTypes.size());
  auto schemes = scanOp->getAttrOfType<DictionaryAttr>(codec::CodecDialect::getSchemesAttrName());
  auto names = llvm::to_vector(scanOp.getColumns().getAsValueRange<StringAttr>());
  for (NamedAttribute named : schemes ? schemes.getValue() : ArrayRef<NamedAttribute>()) {
    StringRef name = named.getName().getValue();
    const auto *found = llvm::find(names, name);
    if (found == names.end())
      return scanOp.emitError() << "names a scheme for column '" << name
                                << "', which the scan does not read";
    unsigned column = found - names.begin();

    auto symbol = cast<FlatSymbolRefAttr>(named.getValue());
    auto scheme = dyn_cast_or_null<codec::SchemeOp>(
        SymbolTable::lookupSymbolIn(context_.module(), symbol.getAttr()));
    if (!scheme)
      return scanOp.emitError() << "reads column '" << name << "' through " << symbol
                                << ", which is not a codec.scheme of the module";
    if (failed(codec::checkReadable(scheme)))
      return failure();

    // A scheme decodes to what Arrow stores: a date reads through an i32.
    Type payload = context_.payloadType(fieldTypes[column]);
    if (!codec::decodesTo(scheme.getElementType(), payload))
      return scanOp.emitError() << "reads column '" << name << "' as " << fieldTypes[column]
                                << ", which " << symbol << " of " << scheme.getElementType()
                                << " does not decode to";
    readings[column].scheme = scheme;
  }

  // After every column's pair, a string's bytes and 64-bit offsets the same
  // as an encoded column's channels.
  int64_t next = fieldTypes.size() * ExecutionUnitABI::pointersPerColumn;
  for (auto [reading, fieldType] : llvm::zip_equal(readings, fieldTypes)) {
    if (reading.scheme) {
      reading.firstBuffer = next;
      next += codec::channelBuffersOf(reading.scheme).size();
    } else if (isa<VarcharType>(valueTypeOf(fieldType))) {
      reading.firstBuffer = next;
      next += 2;
    }
  }
  return readings;
}

SmallVector<FieldValue> UnitEmitter::loadScanned(NamedTableOp scanOp, Value table, Value row) {
  ArrayRef<ColumnReading> readings = scanReadings_.at(scanOp);
  SmallVector<FieldValue> scanned;
  for (auto [column, fieldType] : llvm::enumerate(scanOp.getResult().getType().getFieldTypes())) {
    const ColumnReading &reading = readings[column];
    // What is read is the field, so the call answering with it takes the
    // field's name: the payload comes out of `%lineitem.l_discount#0` and
    // the flag saying whether it is NULL out of `#1`. The function behind
    // the call serves every column of the type and is named for the type
    // instead.
    EmitSite::Scope scope(context_, inputFieldName(scanOp, column), scanOp.getLoc());
    if (reading.scheme)
      scanned.push_back(columns_.loadEncodedField(table, column, reading.firstBuffer,
                                                  reading.scheme, fieldType, row));
    else if (isa<VarcharType>(valueTypeOf(fieldType)))
      scanned.push_back(
          columns_.loadStringField(table, column, reading.firstBuffer, fieldType, row));
    else
      scanned.push_back(columns_.loadField(table, column, fieldType, row));
  }
  return scanned;
}

// The last part of the table's name is enough to tell one column from
// another; the whole of it is a hop away, at the scan the name hangs off.
std::string UnitEmitter::inputFieldName(NamedTableOp scanOp, int64_t column) {
  ArrayAttr table = scanOp.getTable();
  StringRef tableName = cast<StringAttr>(table[table.size() - 1]).getValue();
  return (tableName + "." + cast<StringAttr>(scanOp.getColumns()[column]).getValue()).str();
}

std::string UnitEmitter::outputFieldName(unsigned field, StringRef part) {
  std::string name = ("out." + cast<StringAttr>(rootOp_.getNames()[field]).getValue()).str();
  if (!part.empty())
    name += ("." + part).str();
  return name;
}

FailureOr<SmallVector<Value>> UnitEmitter::emitScan(NamedTableOp scanOp, ValueRange carried,
                                                    RowSink sink) {
  Type index = builder_.getIndexType();
  unsigned input = scanInputs_.lookup(scanOp);
  InputFragments fragments = fragmentsOf(fragmentCounts_, input);

  // Only the driving input is fragmented between the calls of a unit, so
  // it is the only one whose rows `start` and `stride` say anything
  // about. Every other is read whole by every call: the pairings a row of
  // the driving input is in are this call's, whichever row they are with.
  bool drives = input == 0;
  Value lower = drives ? firstDrivingRow_ : context_.constantIndex(0);
  Value step = drives ? drivingRowStride_ : context_.constantIndex(1);

  auto fragmentLoop = builder_.create<scf::ForOp>(loc_, fragments.first, fragments.limit,
                                                  context_.constantIndex(1), carried);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(fragmentLoop.getBody());
    Value fragment = fragmentLoop.getInductionVar();

    // A fragment is its own columns and its own row count, and nothing
    // else about it differs: the row loop is unchanged.
    Value table = columns_.loadBufferPointer(inputs_, fragment);
    Value upper = builder_.create<arith::IndexCastOp>(loc_, index, loadCount(inputRows_, fragment));

    auto rowLoop =
        builder_.create<scf::ForOp>(loc_, lower, upper, step, fragmentLoop.getRegionIterArgs());
    {
      OpBuilder::InsertionGuard rowGuard(builder_);
      builder_.setInsertionPointToStart(rowLoop.getBody());

      auto scanned = loadScanned(scanOp, table, rowLoop.getInductionVar());
      auto advanced = sink(scanned, rowLoop.getRegionIterArgs());
      if (failed(advanced))
        return failure();
      context_.yieldState(*advanced);
    }
    context_.yieldState(rowLoop.getResults());
  }
  return SmallVector<Value>(fragmentLoop.getResults());
}

FailureOr<SmallVector<Value>> UnitEmitter::emitCrossJoin(CrossJoinOp joinOp, ValueRange carried,
                                                         RowSink sink) {
  // The right's rows inside the left's, which is the whole of the
  // pairing: the left's loops run once and the right's once per row of
  // them, so the body sees every pair exactly once. Nothing says these
  // are a join's loops rather than any others, which is why a filter
  // above this fuses into them as it would into a scan's.
  return emitRelation(
      joinOp.getLeft(), carried,
      [&](ArrayRef<FieldValue> leftRow, ValueRange carried) -> FailureOr<SmallVector<Value>> {
        // Held rather than referred to: the right's loops are written
        // between here and the sink that reads it.
        SmallVector<FieldValue> left(leftRow);
        return emitRelation(joinOp.getRight(), carried,
                            [&](ArrayRef<FieldValue> rightRow,
                                ValueRange carried) -> FailureOr<SmallVector<Value>> {
                              auto pair = left;
                              llvm::append_range(pair, rightRow);
                              return sink(pair, carried);
                            });
      });
}

FailureOr<SmallVector<Value>> UnitEmitter::emitJoin(JoinOp joinOp, ValueRange carried,
                                                    RowSink sink) {
  JoinKind kind = joinOp.getKind();
  ArrayRef<Type> rightTypes = joinOp.getRight().getType().getFieldTypes();
  const Probe *probe = probeFor(joinOp);

  // A table only hands over the rows a probe's keys may equal, so of the
  // pairs it skips the condition is false, unless a key is NULL: then the
  // equality is NULL and so may the condition be. A mark tells NULL from
  // false, and the table can tell it only where the condition is that one
  // equality.
  bool marksNullKeys = false;
  if (probe && kind == JoinKind::LeftMark) {
    Block &condition = joinOp.getCondition().front();
    Value holds = cast<YieldOp>(condition.getTerminator()).getValues().front();
    size_t leftWidth = joinOp.getLeft().getType().getFieldTypes().size();
    auto keyArgument = [&](unsigned key, bool build) {
      return condition.getArgument(build ? leftWidth + probe->join->buildColumns[key]
                                         : probe->join->probeFields[key]);
    };
    bool keysNullable = llvm::any_of(llvm::seq(probe->join->probeFields.size()), [&](size_t key) {
      return isa<NullableType>(keyArgument(key, false).getType()) ||
             isa<NullableType>(keyArgument(key, true).getType());
    });
    if (isa<NullableType>(holds.getType()) && keysNullable) {
      auto callOp = holds.getDefiningOp<CallOp>();
      bool justTheKey = probe->join->probeFields.size() == 1 && callOp &&
                        llvm::is_contained(callOp.getArguments(), keyArgument(0, false)) &&
                        llvm::is_contained(callOp.getArguments(), keyArgument(0, true));
      if (!justTheKey)
        return joinOp.emitError() << "no lowering for a mark join by key whose condition can be "
                                     "NULL other than by its one key";
      marksNullKeys = true;
    }
  }

  return emitRelation(
      joinOp.getLeft(), carried,
      [&](ArrayRef<FieldValue> leftRow, ValueRange carried) -> FailureOr<SmallVector<Value>> {
        SmallVector<FieldValue> left(leftRow);
        unsigned outer = carried.size();

        // The flags ride at the end of the state, past what the stages
        // around this join carry.
        SmallVector<Value> flagged(carried);
        flagged.push_back(context_.constantFalse());
        flagged.push_back(context_.constantFalse());

        auto onPair = [&](ArrayRef<FieldValue> rightRow,
                          ValueRange flagged) -> FailureOr<SmallVector<Value>> {
          auto pair = left;
          llvm::append_range(pair, rightRow);
          auto condition = expressions_.emitScalarRegion(joinOp.getCondition(), pair);
          if (failed(condition))
            return failure();
          Value holds = expressions_.trueAndNotNull(*condition);

          SmallVector<Value> state(flagged.take_front(outer));
          if (kind == JoinKind::Left) {
            // The right's fields may be NULL above this, so each is
            // given a flag whether or not it had one.
            for (FieldValue &field : MutableArrayRef(pair).drop_front(left.size()))
              if (!field.nullable())
                field.isNull = context_.constantFalse();
            auto advanced = emitWhere(holds, pair, state, sink);
            if (failed(advanced))
              return failure();
            state = std::move(*advanced);
          }

          Value matched = builder_.create<arith::OrIOp>(loc_, flagged[outer], holds);
          Value sawNull = flagged[outer + 1];
          if (condition->nullable())
            sawNull = builder_.create<arith::OrIOp>(loc_, sawNull, condition->isNull);
          state.push_back(matched);
          state.push_back(sawNull);
          return state;
        };
        auto searched = probe ? emitProbe(*probe, left, flagged, onPair)
                              : emitRelation(joinOp.getRight(), flagged, onPair);
        if (failed(searched))
          return failure();

        ValueRange state = ValueRange(*searched).take_front(outer);
        Value matched = (*searched)[outer];
        Value sawNull = (*searched)[outer + 1];
        if (marksNullKeys)
          sawNull = builder_.create<arith::OrIOp>(
              loc_, sawNull, metNull(*probe, left[probe->join->probeFields.front()]));
        Value unmatched = builder_.create<arith::XOrIOp>(loc_, matched, context_.constantTrue());

        switch (kind) {
        case JoinKind::LeftSemi:
          return emitWhere(matched, left, state, sink);
        case JoinKind::LeftAnti:
          return emitWhere(unmatched, left, state, sink);
        case JoinKind::Left: {
          auto padded = left;
          for (Type type : rightTypes)
            padded.push_back(
                {context_.zeroOf(context_.payloadType(type)), context_.constantTrue()});
          return emitWhere(unmatched, padded, state, sink);
        }
        case JoinKind::LeftMark: {
          // NULL where no pair matched but one was NULL, which is what
          // makes `x NOT IN (..., NULL)` NULL rather than true.
          auto marked = left;
          marked.push_back({matched, builder_.create<arith::AndIOp>(loc_, unmatched, sawNull)});
          return sink(marked, state);
        }
        }
        llvm_unreachable("every join kind is handled above");
      });
}

//===----------------------------------------------------------------------===//
// Pairing by key
//===----------------------------------------------------------------------===//

void UnitEmitter::prepareProbes() {
  probes_.reserve(equiJoins_.size());

  for (auto [index, join] : llvm::enumerate(equiJoins_)) {
    Probe probe;
    probe.join = &join;
    probe.table = columns_.loadBufferPointer(joins_, context_.constantIndex(index));
    probe.firstFragment = fragmentsOf(fragmentCounts_, scanInputs_.lookup(join.buildScan)).first;
    probe.keyWords = keys_.buffer(join.probeFields.size());
    probe.found = keys_.buffer(1);

    joinProbes_[join.joinOp] = probes_.size();
    probes_.push_back(probe);
  }
}

const UnitEmitter::Probe *UnitEmitter::probeFor(Operation *joinOp) const {
  auto found = joinProbes_.find(joinOp);
  return found == joinProbes_.end() ? nullptr : &probes_[found->second];
}

FailureOr<SmallVector<Value>> UnitEmitter::emitProbe(const Probe &probe,
                                                     ArrayRef<FieldValue> probeRow,
                                                     ValueRange carried, RowSink sink) {
  const EquiJoin &join = *probe.join;
  Type i64 = builder_.getI64Type();
  Type index = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());

  // The keys as the runtime reads them, exactly as a group's are, but for
  // a 128-bit key: the table buckets it by its low word, the condition
  // deciding between those that share it.
  auto keyValues = llvm::map_to_vector(join.probeFields, [&](unsigned field) {
    FieldValue key = probeRow[field];
    if (key.payload.getType().getIntOrFloatBitWidth() > 64)
      key.payload = builder_.create<arith::TruncIOp>(loc_, i64, key.payload);
    return key;
  });
  Value keyNulls = keys_.pack(probe.keyWords, keyValues);

  LLVM::LLVMFuncOp find =
      context_.runtimeFunction("meld_join_rows", pointer, {pointer, pointer, i64, pointer});
  Value rowIds = builder_
                     .create<LLVM::CallOp>(
                         loc_, find, ValueRange{probe.table, probe.keyWords, keyNulls, probe.found})
                     .getResult();
  Value found = builder_.create<arith::IndexCastOp>(
      loc_, index, builder_.create<LLVM::LoadOp>(loc_, i64, probe.found));

  // The one loop in place of the right's fragment loop and row loop: a
  // bucket is a run of ids, each saying which fragment its row is in.
  auto loop = builder_.create<scf::ForOp>(loc_, context_.constantIndex(0), found,
                                          context_.constantIndex(1), carried);
  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(loop.getBody());

  auto [fragment, row] = bucketRow(rowIds, loop.getInductionVar(), probe.firstFragment);

  Value table = columns_.loadBufferPointer(inputs_, fragment);
  auto built = loadScanned(join.buildScan, table, row);

  auto advanced = sink(built, loop.getRegionIterArgs());
  if (failed(advanced))
    return failure();
  context_.yieldState(*advanced);
  return SmallVector<Value>(loop.getResults());
}

Value UnitEmitter::metNull(const Probe &probe, FieldValue key) {
  Type i32 = builder_.getI32Type();
  Type i64 = builder_.getI64Type();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Value keyNulls = key.nullable() ? builder_.create<arith::ExtUIOp>(loc_, i64, key.isNull)
                                  : context_.constantI64(0);
  LLVM::LLVMFuncOp metNull = context_.runtimeFunction("meld_join_met_null", i32, {pointer, i64});
  Value met =
      builder_.create<LLVM::CallOp>(loc_, metNull, ValueRange{probe.table, keyNulls}).getResult();
  return builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne, met, context_.zeroOf(i32));
}

std::pair<Value, Value> UnitEmitter::bucketRow(Value rowIds, Value at, Value firstFragment) {
  auto callOp =
      builder_.create<func::CallOp>(loc_, bucketRowFunc(), ValueRange{rowIds, at, firstFragment});
  return {callOp.getResult(0), callOp.getResult(1)};
}

// Resulting function signature:
//     @meld_bucket_row(%arg0: !llvm.ptr, %arg1: index, %arg2: index) -> (index, index)
func::FuncOp UnitEmitter::bucketRowFunc() {
  Type i64 = builder_.getI64Type();
  Type index = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      bucketRowName, builder_.getFunctionType({pointer, index, index}, {index, index}),
      [&](Block *entry) {
        Value rowIds = entry->getArgument(0);
        Value at = entry->getArgument(1);
        Value firstFragment = entry->getArgument(2);

        Value slot = builder_.create<LLVM::GEPOp>(loc_, pointer, i64, rowIds,
                                                  ValueRange{context_.asOffset(at)});
        Value rowId = builder_.create<LLVM::LoadOp>(loc_, i64, slot);

        // The fragment a table names is counted from the build input's
        // first, so that one table serves every call whatever share of
        // the driving table the call was given.
        Value fragment = builder_.create<arith::AddIOp>(
            loc_, firstFragment,
            builder_.create<arith::IndexCastOp>(
                loc_, index,
                builder_.create<arith::ShRUIOp>(loc_, rowId,
                                                context_.constantI64(meldJoinFragmentShift))));
        Value row = builder_.create<arith::IndexCastOp>(
            loc_, index,
            builder_.create<arith::AndIOp>(loc_, rowId, context_.constantI64(meldJoinRowMask)));

        builder_.create<func::ReturnOp>(loc_, ValueRange{fragment, row});
      });
}

FailureOr<SmallVector<Value>> UnitEmitter::emitHashJoin(const Probe &probe, ValueRange carried,
                                                        RowSink sink) {
  auto filterOp = cast<FilterOp>(probe.join->joinOp);
  return emitRelation(
      probe.join->probeSide, carried,
      [&](ArrayRef<FieldValue> leftRow, ValueRange carried) -> FailureOr<SmallVector<Value>> {
        // Held rather than referred to: the probe's loop is written
        // between here and the sink that reads it.
        SmallVector<FieldValue> left(leftRow);
        return emitProbe(probe, left, carried,
                         [&](ArrayRef<FieldValue> rightRow,
                             ValueRange carried) -> FailureOr<SmallVector<Value>> {
                           auto pair = left;
                           llvm::append_range(pair, rightRow);
                           return emitFiltered(filterOp, pair, carried, sink);
                         });
      });
}

FailureOr<SmallVector<Value>> UnitEmitter::emitRelation(Value relation, ValueRange carried,
                                                        RowSink sink) {
  // A root's region takes no arguments, so every relation in it is some
  // operation's result.
  Operation *definingOp = relation.getDefiningOp();

  if (auto scanOp = dyn_cast<NamedTableOp>(definingOp))
    return emitScan(scanOp, carried, sink);

  if (auto joinOp = dyn_cast<CrossJoinOp>(definingOp))
    return emitCrossJoin(joinOp, carried, sink);

  if (auto joinOp = dyn_cast<JoinOp>(definingOp))
    return emitJoin(joinOp, carried, sink);

  if (auto projectOp = dyn_cast<ProjectOp>(definingOp))
    return emitRelation(
        projectOp.getInput(), carried,
        [&](ArrayRef<FieldValue> row, ValueRange carried) -> FailureOr<SmallVector<Value>> {
          auto projected = expressions_.emitRegion(projectOp.getExpressions(), row);
          if (failed(projected))
            return failure();
          return sink(*projected, carried);
        });

  if (auto filterOp = dyn_cast<FilterOp>(definingOp)) {
    // A filter whose condition pairs the rows below it is emitted with
    // the pairing rather than as a stage above it.
    if (const Probe *probe = probeFor(filterOp))
      return emitHashJoin(*probe, carried, sink);

    return emitRelation(
        filterOp.getInput(), carried,
        [&](ArrayRef<FieldValue> row, ValueRange carried) -> FailureOr<SmallVector<Value>> {
          return emitFiltered(filterOp, row, carried, sink);
        });
  }

  return definingOp->emitError() << "no lowering for this relational operation";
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
    EmitSite::Scope scope(context_, outputFieldName(accumulator.measure, accumulator.part),
                          rootOp_.getLoc());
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
  rootOp_ = rootOp;

  // Which input each scan reads is its place among them, and whoever
  // runs the unit binds the tables in that same order; `scansOf` is
  // where the two ends agree on what the order is.
  auto scans = scansOf(rootOp);
  if (scans.empty())
    return rootOp.emitError() << "the root does not read a table";
  for (auto [input, scanOp] : llvm::enumerate(scans)) {
    scanInputs_[scanOp] = input;
    auto reading = readingOf(scanOp);
    if (failed(reading))
      return failure();
    scanReadings_[scanOp] = std::move(*reading);
  }

  equiJoins_ = equiJoinsOf(rootOp);

  auto pipeline = pipelineOf(rootOp);
  if (failed(pipeline))
    return failure();

  if (aggregateOp_) {
    auto measures = aggregateOp_.getResult().getType().getFieldTypes().drop_front(
        cast<YieldOp>(aggregateOp_.getKeys().front().getTerminator()).getValues().size());
    if (llvm::any_of(measures, [](Type type) { return isa<VarcharType>(valueTypeOf(type)); }))
      return rootOp.emitError() << "no lowering for a measure of strings";
  }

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

  Value start = arguments[0], stride = arguments[1];
  fragmentCounts_ = arguments[2];
  context_.setLiteralsBuffer(arguments[3]);
  inputs_ = arguments[4];
  inputRows_ = arguments[5];
  joins_ = arguments[6];
  outputTable_ = arguments[7];
  outputRowsPointer_ = arguments[8];
  outputCapacity_ =
      builder_.create<arith::IndexCastOp>(loc_, builder_.getIndexType(), arguments[9]);
  statusPointer_ = arguments[10];
  context_.setStatusPointer(statusPointer_);

  // A grouped aggregation keeps its running totals in a table it builds in
  // the output buffers, which has to be laid out before any row claims a
  // slot in it. Once, above the fragments, so that a group met in two of
  // them is one group of one table.
  if (aggregates_.grouped() &&
      failed(groups_.prepare(outputTable_, outputFieldTypes_, statusPointer_, aggregateOp_)))
    return failure();

  // Above the fragments: nothing about a probe changes from row to row.
  prepareProbes();

  Type index = builder_.getIndexType();
  auto [firstRow, rowStride] = threadRows(start, stride);
  firstDrivingRow_ = builder_.create<arith::IndexCastOp>(loc_, index, firstRow);
  drivingRowStride_ = builder_.create<arith::IndexCastOp>(loc_, index, rowStride);

  // What the loops carry is the running totals, or where the next row
  // goes, or nothing at all: nothing on a GPU, because a lane claims each
  // row as it writes it, and nothing when the aggregation groups, because
  // the table is where the totals are. Either way a filter that drops a
  // row passes the state on untouched.
  //
  // Every loop carries it, however many a join leaves nested: a fragment
  // picks up where the one before it left off, so rows keep landing after
  // the rows before them and running totals keep adding up.
  SmallVector<Value> initial;
  if (aggregateOp_ && !aggregates_.grouped())
    initial = aggregates_.initialAccumulators();
  else if (!aggregateOp_ && !context_.onGpu())
    initial = SmallVector<Value>{context_.constantIndex(0)};

  auto finished =
      emitRelation(*pipeline, initial, [&](ArrayRef<FieldValue> row, ValueRange carried) {
        return emitAnswer(row, carried);
      });
  if (failed(finished))
    return failure();
  ValueRange results = *finished;

  if (aggregateOp_) {
    // A unit that groups leaves its table as it stands, and says nothing
    // about how many rows it answers with. Squeezing the groups down to
    // the front of the columns is one pass over the whole table that has
    // to happen exactly once per run of the unit, which is not what the
    // body of a unit is: a kernel's every lane runs it, and a CPU thread
    // runs it once per call. So the runtime is called around the unit
    // rather than from inside it.
    if (aggregates_.grouped()) {
      groups_.finish();
      return success();
    }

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
    auto ifOp = builder_.create<scf::IfOp>(loc_, laneHasRows());
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    storeAggregate(results);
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
    lanes = other.lanes;
    groupFolds = other.groupFolds;
    groupTable = other.groupTable;
    dictionaries = other.dictionaries;
    chooseGroupTable = other.chooseGroupTable;
  }
  ConvertMeldToExecutionUnitPass(UnitTarget target, const DictionaryMap *dictionaries,
                                 GroupTableChooser chooseGroupTable, UnitLanes lanes,
                                 GroupFolds groupFolds)
      : dictionaries(dictionaries), chooseGroupTable(std::move(chooseGroupTable)) {
    this->target = target;
    this->lanes = lanes;
    this->groupFolds = groupFolds;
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

  Option<UnitLanes> lanes{
      *this, "lanes", llvm::cl::desc("How a GPU thread gets the rows it processes"),
      llvm::cl::init(UnitLanes::Grid),
      llvm::cl::values(
          clEnumValN(UnitLanes::Grid, "grid", "From its position in the kernel's grid"),
          clEnumValN(UnitLanes::External, "external",
                     "From a meld_thread_rows function that the caller links in"))};

  Option<GroupFolds> groupFolds{
      *this, "group-folds", llvm::cl::desc("How a GPU unit's lanes fold rows into their groups"),
      llvm::cl::init(GroupFolds::Warp),
      llvm::cl::values(clEnumValN(GroupFolds::Lane, "lane", "Each lane folds its own rows"),
                       clEnumValN(GroupFolds::Warp, "warp",
                                  "A warp adds up what its lanes fold into a slot first"))};

  Option<std::string> groupTable{
      *this, "group-table",
      llvm::cl::desc("The kind of table a grouped unit keeps its running totals in"),
      llvm::cl::init(openAddressingGroupTableKind.str())};

  // Not an option: a dictionary is not something a command line can carry.
  // Run from `meld-opt`, the pass has none and a plan that needs one fails.
  const DictionaryMap *dictionaries = nullptr;

  // Takes precedence over `groupTable` when set.
  GroupTableChooser chooseGroupTable;

  void runOnOperation() final;
};

void ConvertMeldToExecutionUnitPass::runOnOperation() {
  ModuleOp module = getOperation();
  OpBuilder builder(module.getContext());

  Type i64 = builder.getI64Type();
  Type pointer = LLVM::LLVMPointerType::get(builder.getContext());
  FunctionType signature = builder.getFunctionType(
      {i64, i64, pointer, pointer, pointer, pointer, pointer, pointer, pointer, i64, pointer}, {});

  SmallVector<Attribute> unitLiterals;

  GroupTableChooser choose = chooseGroupTable ? chooseGroupTable : alwaysGroupTable(groupTable);

  // The schemes go with the plans.
  llvm::SetVector<StringAttr> schemesRead;
  module.walk([&](NamedTableOp scanOp) {
    if (auto schemes =
            scanOp->getAttrOfType<DictionaryAttr>(codec::CodecDialect::getSchemesAttrName()))
      for (NamedAttribute named : schemes)
        schemesRead.insert(cast<FlatSymbolRefAttr>(named.getValue()).getAttr());
  });

  unsigned unitIndex = 0;
  for (PlanOp planOp : llvm::to_vector(module.getOps<PlanOp>())) {
    SymbolTable planSymbols(planOp);

    for (RootOp rootOp : llvm::to_vector(planOp.getBody().getOps<RootOp>())) {
      builder.setInsertionPointToEnd(module.getBody());
      auto funcOp = builder.create<func::FuncOp>(
          rootOp.getLoc(), (executionUnitPrefix + Twine(unitIndex++)).str(), signature);
      Block *entry = funcOp.addEntryBlock();

      OpBuilder bodyBuilder(entry, entry->begin());
      EmitContext context(bodyBuilder, rootOp.getLoc(), module, planSymbols, target, dictionaries,
                          choose, lanes, groupFolds);
      UnitEmitter emitter(context);
      if (failed(emitter.emitRoot(rootOp, entry->getArguments())))
        return signalPassFailure();
      bodyBuilder.create<func::ReturnOp>(rootOp.getLoc());

      unitLiterals.push_back(builder.getArrayAttr(context.literals()));
    }

    planOp.erase();
  }

  for (StringAttr name : schemesRead)
    if (auto scheme = module.lookupSymbol<codec::SchemeOp>(name))
      scheme.erase();

  // A plan with no values written into it says nothing, so a module
  // carrying the attribute is one where some unit reads a literal.
  if (llvm::any_of(unitLiterals,
                   [](Attribute literals) { return !cast<ArrayAttr>(literals).empty(); }))
    module->setAttr(unitLiteralsAttrName, builder.getArrayAttr(unitLiterals));
}

} // namespace

GroupTableChooser mlir::meld::alwaysGroupTable(StringRef kind) {
  return [kind = kind.str()](AggregateOp) -> StringRef { return kind; };
}

std::unique_ptr<Pass> mlir::meld::createConvertMeldToExecutionUnitPass(
    UnitTarget target, const DictionaryMap *dictionaries, GroupTableChooser chooseGroupTable,
    UnitLanes lanes, GroupFolds groupFolds) {
  return std::make_unique<ConvertMeldToExecutionUnitPass>(
      target, dictionaries, std::move(chooseGroupTable), lanes, groupFolds);
}
