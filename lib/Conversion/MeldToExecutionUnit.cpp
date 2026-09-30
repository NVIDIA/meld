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
//===----------------------------------------------------------------------===//

#include "meld/Conversion/MeldToExecutionUnit.h"

#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Runtime/GroupTable.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral bitLoaderName = "meld_load_bit";
constexpr StringLiteral bitStorerName = "meld_store_bit";
constexpr StringLiteral rowClaimerName = "meld_claim_row";
constexpr StringLiteral threadRowsName = "meld_thread_rows";
constexpr StringLiteral payloadLoaderPrefix = "meld_load_payload_";
constexpr StringLiteral fieldLoaderPrefix = "meld_load_field_";
constexpr StringLiteral fieldStorerPrefix = "meld_store_field_";
constexpr StringLiteral groupFolderPrefix = "meld_fold_group_";
constexpr StringLiteral accumulatorFolderPrefix = "meld_fold_";
constexpr StringLiteral wordPackerPrefix = "meld_pack_words";

//===----------------------------------------------------------------------===//
// Values as the generated code carries them
//===----------------------------------------------------------------------===//

/// One field of the row being computed. A type that admits NULL is two
/// registers, the payload and the flag saying the payload means nothing; a
/// type that does not is the payload alone. A NULL's payload is zero, so
/// that code reading it without consulting the flag still reads something
/// defined.
struct FieldValue {
  Value payload;
  Value isNull;

  bool nullable() const { return static_cast<bool>(isNull); }
};

/// What an aggregate function keeps between rows.
///
/// Every one of these is a running value and, for those that can see no
/// rows at all, a flag saying whether it has seen one. SUM of nothing is
/// NULL rather than zero, and the flag is how that is told apart from a sum
/// that happens to be zero. COUNT of nothing is zero, so it carries no flag.
struct Accumulator {
  AggregateKind kind;
  /// The type the running value is held in, which is the measure's own
  /// result type: Substrait's `sum:fp64` answers in fp64.
  Type payload;
  /// Whether the measure is over a value at all. `count()` is not, and
  /// counts rows.
  bool hasArgument = true;

  bool tracksSeen() const { return kind != AggregateKind::Count; }
};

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

//===----------------------------------------------------------------------===//
// UnitEmitter
//===----------------------------------------------------------------------===//

class UnitEmitter {
public:
  UnitEmitter(OpBuilder &builder, Location loc, ModuleOp module, SymbolTable &planSymbols,
              UnitTarget unitTarget)
      : builder_(builder), loc_(loc), module_(module), planSymbols_(planSymbols),
        unitTarget_(unitTarget) {}

  /// Emits the body of the unit computing `rootOp` at the builder's
  /// insertion point, reading the unit's parameters from `arguments`. An
  /// aggregating root leaves a row of running totals behind, one per CPU
  /// thread or GPU lane, which the runtime combines.
  LogicalResult emitRoot(RootOp rootOp, ValueRange arguments);

private:
  bool onGpu() const { return unitTarget_ == UnitTarget::Gpu; }

  /// The rows this thread is to run, given the `start` and `stride` the
  /// unit was called with.
  ///
  /// A CPU thread is told both outright. A GPU lane is told where in the
  /// grid it is instead, and the two compose rather than one replacing the
  /// other: the lane runs the rows `start + lane`, stepping by `stride`
  /// times the number of lanes. Calling a kernel with 0 and 1, which is
  /// what the runtime does, hands each lane its own rows.
  std::pair<Value, Value> threadRows(Value start, Value stride);
  func::FuncOp threadRowsFunc();

  /// The index of the output row this thread may write, and a claim on it.
  ///
  /// One CPU thread owns its output buffer, so the loop carries where the
  /// next row goes and this is not used. On a GPU every lane writes to the
  /// same buffer, and the count of rows written is also the claim on the
  /// next one: bumping it atomically both reserves a row and keeps the
  /// count. Nothing orders the lanes, so nothing orders the rows.
  Value claimOutputRow();
  func::FuncOp claimOutputRowFunc();

  /// The type a field is held in, which is also how Arrow stores it: a date
  /// is a day count, a timestamp a tick count, everything else itself.
  Type payloadType(Type fieldType) const;

  /// Whether a field's values buffer is a bitmap rather than an array of
  /// elements, which is how Arrow stores booleans.
  static bool isBitPacked(Type payloadType);

  /// Ends the block being built with the state it carries to the next
  /// iteration, if it carries any. MLIR's builders write the `scf.yield`
  /// themselves for a loop or conditional with no results, and a block
  /// takes only one terminator, so there is nothing left to do for those.
  /// A loop carries nothing only when a GPU lane is streaming rows out: it
  /// claims each output row as it writes it, so no position has to travel
  /// with the loop. A GPU lane that aggregates carries its running totals,
  /// the same as a CPU chunk.
  void yieldState(ValueRange state);

  /// A constant standing for `value`, made once per function and cached.
  /// It's defined at the top of the function.
  Value constantOf(TypedAttr value);

  Value constantIndex(int64_t value);
  Value constantI64(int64_t value);
  Value constantTrue();
  Value constantFalse();
  Value zeroOf(Type type);

  /// The value one of an integer `type`: the row a count adds, and the
  /// lone bit a mask is shifted from.
  Value oneOf(Type type);

  Value negate(Value condition);

  /// A row or byte number as an address computation takes it. Rows are
  /// counted in `index`, which the loop and the arithmetic around it use,
  /// and LLVM's getelementptr wants a definite width.
  Value asOffset(Value indexValue);

  /// Loads bit `index` of the bitmap at `bitmap`, in Arrow's order: byte
  /// `index / 8`, and within it the bit `index % 8` counting from the least
  /// significant end.
  Value loadBit(Value bitmap, Value index);
  func::FuncOp loadBitFunc();

  /// Writes `value` into bit `index` of `bitmap`.
  void storeBit(Value bitmap, Value index, Value value);
  func::FuncOp storeBitFunc();

  /// The `which`th pointer of a flat array of buffer pointers.
  Value loadBufferPointer(Value table, Value which);
  Value valuesPointer(Value table, Value column);
  Value validityPointer(Value table, Value column);

  /// Where column `column`'s `which` pointer sits in that array.
  Value bufferSlot(Value column, int64_t which);

  /// Where the value of row `row` of a column of `payload` sits. Not for
  /// a boolean, which is a bit of a bitmap and has no address of its own.
  Value payloadPointer(Value table, Value column, Type payload, Value row);

  /// The value of a field, without asking whether it is NULL. A running
  /// total read back out of the table wants this: whether the group has
  /// seen a value decides what the answer is, not what to fold into.
  Value loadPayload(Value table, Value column, Type payload, Value row);
  func::FuncOp loadPayloadFunc(Type payload);

  /// Reads column `column` of `table` at `row`. One function serves every
  /// column of a type, so the name carries the type rather than the column.
  /// A column admitting no NULL is read by the payload loader itself, that
  /// being all there is to reading one.
  FieldValue loadField(Value table, int64_t column, Type fieldType, Value row);
  func::FuncOp loadFieldFunc(Type fieldType);

  /// Writes `value` into column `column` of `table` at `row`, named after the
  /// type the same way the loader is.
  void storeField(Value table, int64_t column, Type fieldType, Value row, FieldValue value);
  func::FuncOp storeFieldFunc(Type fieldType);

  /// Evaluates `region` with `inputs` bound to its block arguments and
  /// returns what it yields. Bindings made inside are dropped afterwards,
  /// but those already in scope stay: an arm of a conditional sees the row
  /// the region around it is computing.
  FailureOr<SmallVector<FieldValue>> emitRegion(Region &region, ArrayRef<FieldValue> inputs);

  /// Evaluates a region the verifier pins to a single yielded value, which
  /// is every arm of a conditional and every filter's condition.
  FailureOr<FieldValue> emitScalarRegion(Region &region, ArrayRef<FieldValue> inputs);

  FailureOr<FieldValue> emitOp(Operation *op);
  FailureOr<FieldValue> emitCall(CallOp callOp);

  /// A call as the lowering of one reads it: the operation, the name of the
  /// callee with the resolved signature stripped, and the arguments both as
  /// the loop carries them and as bare payloads.
  struct Call {
    CallOp op;
    StringRef name;
    SmallVector<FieldValue> arguments;
    SmallVector<Value> operands;
    bool resultNullable;
    bool isFloat;

    /// An error against the call. The handle is a pointer, so reporting
    /// through it leaves the call itself untouched.
    InFlightDiagnostic emitError() const { return CallOp(op).emitError(); }
  };

  /// `value` with the NULL flag a strict function gives its result.
  FieldValue withStrictNullFlag(const Call &call, Value value);

  /// The error a call of the wrong length gets.
  InFlightDiagnostic wrongArity(const Call &call, unsigned expected);

  /// The two operands compared under the predicate their type calls for.
  Value compareOperands(const Call &call, arith::CmpIPredicate intPredicate,
                        arith::CmpFPredicate floatPredicate);

  FailureOr<FieldValue> emitArithmetic(const Call &call);
  FailureOr<FieldValue> emitComparison(const Call &call);
  FailureOr<FieldValue> emitBetween(const Call &call);
  FailureOr<FieldValue> emitNot(const Call &call);
  FailureOr<FieldValue> emitAndOr(const Call &call);

  FailureOr<FieldValue> emitCast(CastOp castOp);
  FailureOr<FieldValue> emitIfThen(IfThenOp ifThenOp);

  /// The types an `scf.if` standing in for `ifThenOp` yields: the payload,
  /// and the NULL flag when the operation's result admits one.
  SmallVector<Type> packedIfThenResultTypes(IfThenOp ifThenOp);

  /// `value` as an arm of that `scf.if` yields it, matching
  /// `packedIfThenResultTypes`.
  SmallVector<Value> packIfThenResult(IfThenOp ifThenOp, FieldValue value);

  /// Emits clause `clause` of `ifThenOp` and the clauses after it as nested
  /// `scf.if`s, the else arm innermost, and returns what the outermost
  /// yields.
  FailureOr<SmallVector<Value>> emitClause(IfThenOp ifThenOp, unsigned clause);

  /// The NULL flag of a strict function: NULL when any argument is, and
  /// nothing at all when no argument can be.
  Value isAnyNull(ArrayRef<FieldValue> arguments);

  /// What a condition has to be for the thing it guards to happen, a NULL
  /// counting as false.
  Value trueAndNotNull(FieldValue value);

  /// The chain of relational operations between a root's scan and what it
  /// yields, scan first, with any aggregation at the top left out of it and
  /// put in `aggregateOp` instead.
  FailureOr<SmallVector<Operation *>> collectPipeline(RootOp rootOp);

  /// Emits the pipeline from `stage` onwards for one row, and returns the
  /// state the loop carries on to the next row. A filter that drops a row
  /// returns the state it was given, untouched.
  FailureOr<SmallVector<Value>> emitStage(ArrayRef<Operation *> pipeline, size_t stage,
                                          ArrayRef<FieldValue> row, ValueRange carried);

  /// Reads the keys and measures of `aggregateOp` and how they accumulate.
  LogicalResult collectAccumulators(AggregateOp aggregateOp);

  SmallVector<Value> initialAccumulators();

  /// What an aggregate answers over no rows at all, as a value rather than
  /// as the absence of one: zero for a sum or a count, and for a least or
  /// a greatest the far end of the type, which any value it meets beats.
  Value identityOf(const Accumulator &accumulator);

  /// Whether a row is one this measure counts, which every row is except a
  /// NULL where a value was wanted.
  Value measureCounts(const Accumulator &accumulator, FieldValue value);

  /// Evaluates the measures region over `row` and returns what each
  /// measure is to accumulate, in the order of `accumulators_`. A measure
  /// over nothing at all, which is `count()`, has no value here.
  FailureOr<SmallVector<FieldValue>> measureArguments(ArrayRef<FieldValue> row);

  /// Folds one row's measure arguments into the running state.
  FailureOr<SmallVector<Value>> updateAccumulators(ArrayRef<FieldValue> row, ValueRange carried);

  /// One accumulator's state after `value`, which is skipped when NULL.
  SmallVector<Value> foldAccumulator(const Accumulator &accumulator, ValueRange state,
                                     FieldValue value);
  func::FuncOp foldAccumulatorFunc(const Accumulator &accumulator);

  /// What an accumulator answers once every row has been through it.
  FieldValue finishAccumulator(const Accumulator &accumulator, ValueRange state);

  /// Writes the row of running totals this thread arrived at.
  void storeAggregate(ValueRange carried);

  /// Whether the aggregation groups, which is what puts a hash table in
  /// the output buffers instead of running totals in the loop.
  bool grouped() const { return groupKeys_ != 0; }

  /// A declaration of one of the runtime's functions, added to the module
  /// the first time it is asked for.
  LLVM::LLVMFuncOp runtimeFunction(StringRef name, Type result, ArrayRef<Type> arguments);

  /// Room for `words` words of a row, in the unit's own frame. One array
  /// serves every row: it is written and read within the call below it.
  Value keyBuffer(size_t words);

  /// A key spelled the one way the table is to see it, so that two keys
  /// standing for one value are the same bits. Only a float needs it.
  FieldValue canonicalKey(FieldValue key);

  /// A payload as the single word the runtime is handed it in.
  Value valueBits(Value payload);

  /// Writes `values` into `buffer`, a word each, and answers with the mask
  /// of which of them are NULL. One function serves every row of a shape,
  /// so the name carries the types packed and which of them admit NULL,
  /// that being all the packing depends on.
  Value packWords(Value buffer, ArrayRef<FieldValue> values);
  func::FuncOp packWordsFunc(ArrayRef<FieldValue> values);

  /// Accumulates one row into the group it belongs to.
  LogicalResult emitGroupUpdate(ArrayRef<FieldValue> row);

  /// The atomic this accumulator folds with.
  LLVM::AtomicBinOp atomicFold(const Accumulator &accumulator);

  /// Folds `value` into the measure the group at `slot` keeps in column
  /// `column`, while every other lane of the launch may be folding into
  /// the same slot at the same instant.
  void foldGroupAtomically(const Accumulator &accumulator, unsigned column, Value slot,
                           FieldValue value);
  func::FuncOp foldGroupAtomicallyFunc(const Accumulator &accumulator, bool nullable);

  OpBuilder &builder_;
  Location loc_;
  ModuleOp module_;
  SymbolTable &planSymbols_;
  UnitTarget unitTarget_;

  DenseMap<Value, FieldValue> bindings_;

  /// Constants cache, by function.
  DenseMap<std::pair<Block *, Attribute>, Value> constants_;

  Value outputTable_;
  Value outputRowsPointer_;
  SmallVector<Type> outputFieldTypes_;

  /// Null unless the root aggregates, in which case the loop carries
  /// running totals rather than writing a row per row.
  AggregateOp aggregateOp_;
  SmallVector<Accumulator> accumulators_;

  /// How many of the output columns are grouping keys, which is none when
  /// the aggregation groups by nothing. The measures are the columns after
  /// them.
  unsigned groupKeys_ = 0;

  /// What the runtime is handed to find a row's slot in the table a
  /// grouped aggregation builds in the output buffers: the table itself,
  /// the keys it is handed one row at a time in, and what a measure of a
  /// group nothing has been folded into yet holds, which is written once
  /// and read at every claim.
  Value groupTable_;
  Value keyWords_;
  Value measureIdentities_;
};

//===----------------------------------------------------------------------===//
// Types and constants
//===----------------------------------------------------------------------===//

Type UnitEmitter::payloadType(Type fieldType) const {
  if (auto nullableType = dyn_cast<NullableType>(fieldType))
    fieldType = nullableType.getValueType();
  if (isa<DateType>(fieldType))
    return builder_.getI32Type();
  if (isa<TimestampType>(fieldType))
    return builder_.getI64Type();
  return fieldType;
}

bool UnitEmitter::isBitPacked(Type payloadType) {
  auto intType = dyn_cast<IntegerType>(payloadType);
  return intType && intType.getWidth() == 1;
}

void UnitEmitter::yieldState(ValueRange state) {
  if (state.empty())
    return;
  builder_.create<scf::YieldOp>(loc_, state);
}

Value UnitEmitter::constantOf(TypedAttr value) {
  // Find the body of the function, which owns the constant.
  Region *body = builder_.getInsertionBlock()->getParent();
  while (!body->getParentOp()->hasTrait<OpTrait::IsIsolatedFromAbove>())
    body = body->getParentOp()->getParentRegion();
  Block *entry = &body->front();

  Value &cached = constants_[{entry, value}];
  if (!cached) {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(entry);
    cached = builder_.create<arith::ConstantOp>(loc_, value);
  }
  return cached;
}

Value UnitEmitter::constantIndex(int64_t value) { return constantOf(builder_.getIndexAttr(value)); }

Value UnitEmitter::constantI64(int64_t value) {
  return constantOf(builder_.getI64IntegerAttr(value));
}

Value UnitEmitter::constantTrue() { return constantOf(builder_.getBoolAttr(true)); }

Value UnitEmitter::constantFalse() { return constantOf(builder_.getBoolAttr(false)); }

Value UnitEmitter::zeroOf(Type type) {
  if (auto floatType = dyn_cast<FloatType>(type))
    return constantOf(
        builder_.getFloatAttr(floatType, APFloat::getZero(floatType.getFloatSemantics())));
  return constantOf(builder_.getIntegerAttr(type, 0));
}

Value UnitEmitter::oneOf(Type type) { return constantOf(builder_.getIntegerAttr(type, 1)); }

Value UnitEmitter::negate(Value condition) {
  return builder_.create<arith::XOrIOp>(loc_, condition, constantTrue());
}

Value UnitEmitter::asOffset(Value indexValue) {
  return builder_.create<arith::IndexCastOp>(loc_, builder_.getI64Type(), indexValue);
}

//===----------------------------------------------------------------------===//
// Which rows a thread runs, and where it puts them
//===----------------------------------------------------------------------===//

std::pair<Value, Value> UnitEmitter::threadRows(Value start, Value stride) {
  if (!onGpu())
    return {start, stride};

  auto callOp = builder_.create<func::CallOp>(loc_, threadRowsFunc(), ValueRange{start, stride});
  return {callOp.getResult(0), callOp.getResult(1)};
}

// Resulting function signature: @meld_thread_rows(%arg0: i64, %arg1: i64) -> (i64, i64)
func::FuncOp UnitEmitter::threadRowsFunc() {
  if (auto existing = module_.lookupSymbol<func::FuncOp>(threadRowsName))
    return existing;

  MLIRContext *context = builder_.getContext();
  Type i32 = builder_.getI32Type();
  Type i64 = builder_.getI64Type();

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp = moduleBuilder.create<func::FuncOp>(
      loc, threadRowsName, moduleBuilder.getFunctionType({i64, i64}, {i64, i64}));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

  Value start = entry->getArgument(0);
  Value stride = entry->getArgument(1);
  auto widen = [&](Value value) -> Value {
    return builder_.create<arith::ExtUIOp>(loc_, i64, value);
  };

  Value lane = builder_.create<arith::AddIOp>(
      loc_, widen(builder_.create<NVVM::ThreadIdXOp>(loc_, i32)),
      builder_.create<arith::MulIOp>(loc_, widen(builder_.create<NVVM::BlockIdXOp>(loc_, i32)),
                                     widen(builder_.create<NVVM::BlockDimXOp>(loc_, i32))));
  Value lanes =
      builder_.create<arith::MulIOp>(loc_, widen(builder_.create<NVVM::GridDimXOp>(loc_, i32)),
                                     widen(builder_.create<NVVM::BlockDimXOp>(loc_, i32)));

  Value firstRow = builder_.create<arith::AddIOp>(loc_, start, lane);
  Value rowStride = builder_.create<arith::MulIOp>(loc_, stride, lanes);

  builder_.create<func::ReturnOp>(loc_, ValueRange{firstRow, rowStride});
  return funcOp;
}

Value UnitEmitter::claimOutputRow() {
  return builder_.create<func::CallOp>(loc_, claimOutputRowFunc(), ValueRange{outputRowsPointer_})
      .getResult(0);
}

// Resulting function signature: @meld_claim_row(%arg0: !llvm.ptr) -> index
func::FuncOp UnitEmitter::claimOutputRowFunc() {
  if (auto existing = module_.lookupSymbol<func::FuncOp>(rowClaimerName))
    return existing;

  MLIRContext *context = builder_.getContext();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(context);

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp = moduleBuilder.create<func::FuncOp>(
      loc, rowClaimerName, moduleBuilder.getFunctionType({pointer}, {indexType}));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

  Value claimed =
      builder_.create<LLVM::AtomicRMWOp>(loc_, LLVM::AtomicBinOp::add, entry->getArgument(0),
                                         constantI64(1), LLVM::AtomicOrdering::monotonic);
  Value row = builder_.create<arith::IndexCastOp>(loc_, indexType, claimed);

  builder_.create<func::ReturnOp>(loc_, row);
  return funcOp;
}

//===----------------------------------------------------------------------===//
// Buffers
//===----------------------------------------------------------------------===//

Value UnitEmitter::loadBit(Value bitmap, Value index) {
  return builder_.create<func::CallOp>(loc_, loadBitFunc(), ValueRange{bitmap, index}).getResult(0);
}

// Resulting function signature: @meld_load_bit(%arg0: !llvm.ptr, %arg1: index) -> i1
func::FuncOp UnitEmitter::loadBitFunc() {
  if (auto existing = module_.lookupSymbol<func::FuncOp>(bitLoaderName))
    return existing;

  MLIRContext *context = builder_.getContext();
  Type i1 = builder_.getI1Type();
  Type i8 = builder_.getI8Type();
  Type pointer = LLVM::LLVMPointerType::get(context);

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp = moduleBuilder.create<func::FuncOp>(
      loc, bitLoaderName, moduleBuilder.getFunctionType({pointer, builder_.getIndexType()}, {i1}));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

  Value bitmap = entry->getArgument(0);
  Value index = entry->getArgument(1);

  Value byteIndex = builder_.create<arith::ShRUIOp>(loc_, index, constantIndex(3));
  Value bytePointer =
      builder_.create<LLVM::GEPOp>(loc_, pointer, i8, bitmap, ValueRange{asOffset(byteIndex)});
  Value byte = builder_.create<LLVM::LoadOp>(loc_, i8, bytePointer);

  Value bitIndex = builder_.create<arith::AndIOp>(loc_, index, constantIndex(7));
  Value shift = builder_.create<arith::IndexCastOp>(loc_, i8, bitIndex);
  Value shifted = builder_.create<arith::ShRUIOp>(loc_, byte, shift);
  Value bit = builder_.create<arith::TruncIOp>(loc_, i1, shifted);

  builder_.create<func::ReturnOp>(loc_, bit);
  return funcOp;
}

void UnitEmitter::storeBit(Value bitmap, Value index, Value value) {
  builder_.create<func::CallOp>(loc_, storeBitFunc(), ValueRange{bitmap, index, value});
}

// Resulting function signature: @meld_store_bit(%arg0: !llvm.ptr, %arg1: index, %arg2: i1)
func::FuncOp UnitEmitter::storeBitFunc() {
  if (auto existing = module_.lookupSymbol<func::FuncOp>(bitStorerName))
    return existing;

  MLIRContext *context = builder_.getContext();
  Type i1 = builder_.getI1Type();
  Type i8 = builder_.getI8Type();
  Type pointer = LLVM::LLVMPointerType::get(context);

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp = moduleBuilder.create<func::FuncOp>(
      loc, bitStorerName,
      moduleBuilder.getFunctionType({pointer, builder_.getIndexType(), i1}, {}));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

  Value bitmap = entry->getArgument(0);
  Value index = entry->getArgument(1);
  Value value = entry->getArgument(2);

  // Setting a bit is a read and a write of the byte around it, and on a
  // GPU the other bits of that byte belong to other lanes: eight rows to
  // a byte, written by eight lanes at once, of which seven would lose
  // their bit. So the device sets it in one indivisible step instead, on
  // the 32-bit word containing it, which is the smallest an NVIDIA card
  // will do atomically.
  //
  // Word and bit are worked out the way Arrow lays a bitmap out, which
  // reads a word the same way on any machine Meld targets: both are
  // little-endian, so bit `i` of the buffer is bit `i % 32` of word
  // `i / 32`.
  if (onGpu()) {
    Type i32 = builder_.getI32Type();
    Value wordIndex = builder_.create<arith::ShRUIOp>(loc_, index, constantIndex(5));
    Value wordPointer =
        builder_.create<LLVM::GEPOp>(loc_, pointer, i32, bitmap, ValueRange{asOffset(wordIndex)});

    Value bitIndex = builder_.create<arith::AndIOp>(loc_, index, constantIndex(31));
    Value shift = builder_.create<arith::IndexCastOp>(loc_, i32, bitIndex);
    Value mask = builder_.create<arith::ShLIOp>(loc_, oneOf(i32), shift);
    Value bits = builder_.create<arith::SelectOp>(loc_, value, mask, zeroOf(i32));

    builder_.create<LLVM::AtomicRMWOp>(loc_, LLVM::AtomicBinOp::_or, wordPointer, bits,
                                       LLVM::AtomicOrdering::monotonic);
    builder_.create<func::ReturnOp>(loc_);
    return funcOp;
  }
  Value byteIndex = builder_.create<arith::ShRUIOp>(loc_, index, constantIndex(3));
  Value bytePointer =
      builder_.create<LLVM::GEPOp>(loc_, pointer, i8, bitmap, ValueRange{asOffset(byteIndex)});
  Value byte = builder_.create<LLVM::LoadOp>(loc_, i8, bytePointer);

  Value bitIndex = builder_.create<arith::AndIOp>(loc_, index, constantIndex(7));
  Value shift = builder_.create<arith::IndexCastOp>(loc_, i8, bitIndex);
  Value mask = builder_.create<arith::ShLIOp>(loc_, oneOf(i8), shift);
  Value bits = builder_.create<arith::SelectOp>(loc_, value, mask, zeroOf(i8));
  builder_.create<LLVM::StoreOp>(loc_, builder_.create<arith::OrIOp>(loc_, byte, bits),
                                 bytePointer);
  builder_.create<func::ReturnOp>(loc_);
  return funcOp;
}

Value UnitEmitter::loadBufferPointer(Value table, Value which) {
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Value slot =
      builder_.create<LLVM::GEPOp>(loc_, pointer, pointer, table, ValueRange{asOffset(which)});
  return builder_.create<LLVM::LoadOp>(loc_, pointer, slot);
}

Value UnitEmitter::valuesPointer(Value table, Value column) {
  return loadBufferPointer(table, bufferSlot(column, ExecutionUnitABI::valuesPointerOffset));
}

Value UnitEmitter::validityPointer(Value table, Value column) {
  return loadBufferPointer(table, bufferSlot(column, ExecutionUnitABI::validityPointerOffset));
}

Value UnitEmitter::bufferSlot(Value column, int64_t which) {
  Value slot = builder_.create<arith::MulIOp>(loc_, column,
                                              constantIndex(ExecutionUnitABI::pointersPerColumn));
  if (which == 0)
    return slot;
  return builder_.create<arith::AddIOp>(loc_, slot, constantIndex(which));
}

Value UnitEmitter::payloadPointer(Value table, Value column, Type payload, Value row) {
  return builder_.create<LLVM::GEPOp>(loc_, LLVM::LLVMPointerType::get(builder_.getContext()),
                                      payload, valuesPointer(table, column),
                                      ValueRange{asOffset(row)});
}

Value UnitEmitter::loadPayload(Value table, Value column, Type payload, Value row) {
  auto callOp =
      builder_.create<func::CallOp>(loc_, loadPayloadFunc(payload), ValueRange{table, column, row});
  return callOp.getResult(0);
}

// Resulting function signature:
//   @meld_load_payload_i64(%arg0: !llvm.ptr, %arg1: index, %arg2: index) -> i64
func::FuncOp UnitEmitter::loadPayloadFunc(Type payload) {
  std::string name = payloadLoaderPrefix.str();
  llvm::raw_string_ostream(name) << payload;

  if (auto existing = module_.lookupSymbol<func::FuncOp>(name))
    return existing;

  MLIRContext *context = builder_.getContext();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(context);

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp = moduleBuilder.create<func::FuncOp>(
      loc, name, moduleBuilder.getFunctionType({pointer, indexType, indexType}, {payload}));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

  Value table = entry->getArgument(0);
  Value column = entry->getArgument(1);
  Value row = entry->getArgument(2);

  Value loaded =
      isBitPacked(payload)
          ? loadBit(valuesPointer(table, column), row)
          : builder_
                .create<LLVM::LoadOp>(loc_, payload, payloadPointer(table, column, payload, row))
                .getResult();
  builder_.create<func::ReturnOp>(loc_, loaded);
  return funcOp;
}

FieldValue UnitEmitter::loadField(Value table, int64_t column, Type fieldType, Value row) {
  auto callOp = builder_.create<func::CallOp>(loc_, loadFieldFunc(fieldType),
                                              ValueRange{table, constantIndex(column), row});
  Value isNull = isa<NullableType>(fieldType) ? callOp.getResult(1) : Value();
  return FieldValue{callOp.getResult(0), isNull};
}

// Resulting function signature:
//   @meld_load_field_nullable_i64(%arg0: !llvm.ptr, %arg1: index, %arg2: index) -> (i64, i1)
func::FuncOp UnitEmitter::loadFieldFunc(Type fieldType) {
  Type payload = payloadType(fieldType);

  // Consulting the validity bitmap is the whole of what this adds, so a
  // column with no bitmap to consult is the payload loader itself.
  if (!isa<NullableType>(fieldType))
    return loadPayloadFunc(payload);

  // A date and an i32 are the same load, so they are the same function: the
  // name says what is read, not what the plan called it.
  std::string name = fieldLoaderPrefix.str() + "nullable_";
  llvm::raw_string_ostream(name) << payload;

  if (auto existing = module_.lookupSymbol<func::FuncOp>(name))
    return existing;

  MLIRContext *context = builder_.getContext();
  Type i1 = builder_.getI1Type();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(context);

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp = moduleBuilder.create<func::FuncOp>(
      loc, name, moduleBuilder.getFunctionType({pointer, indexType, indexType}, {payload, i1}));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

  Value table = entry->getArgument(0);
  Value column = entry->getArgument(1);
  Value row = entry->getArgument(2);
  Value loaded = loadPayload(table, column, payload, row);

  // Arrow leaves out a validity bitmap whose every bit is set, and the
  // runtime passes a null pointer in its place. Nothing is NULL then.
  Value validity = validityPointer(table, column);
  Value absent = builder_.create<LLVM::ICmpOp>(loc_, LLVM::ICmpPredicate::eq, validity,
                                               builder_.create<LLVM::ZeroOp>(loc_, pointer));

  auto ifOp = builder_.create<scf::IfOp>(loc_, TypeRange{i1}, absent,
                                         /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    builder_.create<scf::YieldOp>(loc_, ValueRange{constantFalse()});

    builder_.setInsertionPointToStart(ifOp.elseBlock());
    builder_.create<scf::YieldOp>(loc_, ValueRange{negate(loadBit(validity, row))});
  }

  builder_.create<func::ReturnOp>(loc_, ValueRange{loaded, ifOp.getResult(0)});
  return funcOp;
}

void UnitEmitter::storeField(Value table, int64_t column, Type fieldType, Value row,
                             FieldValue value) {
  SmallVector<Value> arguments{table, constantIndex(column), row, value.payload};
  // A column that admits NULL takes the flag even from a value that cannot be
  // one, which then says so.
  if (isa<NullableType>(fieldType))
    arguments.push_back(value.nullable() ? value.isNull : constantFalse());
  builder_.create<func::CallOp>(loc_, storeFieldFunc(fieldType), arguments);
}

// Resulting function signature, the last argument there only for a field that
// admits NULL:
//   @meld_store_field_i64(%arg0: !llvm.ptr, %arg1: index, %arg2: index, %arg3: i64, %arg4: i1)
func::FuncOp UnitEmitter::storeFieldFunc(Type fieldType) {
  Type payload = payloadType(fieldType);
  bool nullable = isa<NullableType>(fieldType);

  std::string name = fieldStorerPrefix.str();
  if (nullable)
    name += "nullable_";
  llvm::raw_string_ostream(name) << payload;

  if (auto existing = module_.lookupSymbol<func::FuncOp>(name))
    return existing;

  MLIRContext *context = builder_.getContext();
  Type i1 = builder_.getI1Type();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(context);

  SmallVector<Type> arguments{pointer, indexType, indexType, payload};
  if (nullable)
    arguments.push_back(i1);

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp =
      moduleBuilder.create<func::FuncOp>(loc, name, moduleBuilder.getFunctionType(arguments, {}));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

  Value table = entry->getArgument(0);
  Value column = entry->getArgument(1);
  Value row = entry->getArgument(2);
  Value stored = entry->getArgument(3);
  Value values = valuesPointer(table, column);

  if (isBitPacked(payload)) {
    storeBit(values, row, stored);
  } else {
    Value element =
        builder_.create<LLVM::GEPOp>(loc_, pointer, payload, values, ValueRange{asOffset(row)});
    builder_.create<LLVM::StoreOp>(loc_, stored, element);
  }

  // The validity bitmap arrives zeroed, which reads as every row NULL, so
  // a row that is not says so with its bit.
  if (nullable)
    storeBit(validityPointer(table, column), row, negate(entry->getArgument(4)));

  builder_.create<func::ReturnOp>(loc_);
  return funcOp;
}

//===----------------------------------------------------------------------===//
// Expressions
//===----------------------------------------------------------------------===//

Value UnitEmitter::isAnyNull(ArrayRef<FieldValue> arguments) {
  Value result;
  for (const FieldValue &argument : arguments) {
    if (!argument.nullable())
      continue;
    result = result ? builder_.create<arith::OrIOp>(loc_, result, argument.isNull).getResult()
                    : argument.isNull;
  }
  return result;
}

Value UnitEmitter::trueAndNotNull(FieldValue value) {
  if (!value.nullable())
    return value.payload;
  return builder_.create<arith::AndIOp>(loc_, value.payload, negate(value.isNull));
}

FieldValue UnitEmitter::withStrictNullFlag(const Call &call, Value value) {
  if (!call.resultNullable)
    return FieldValue{value, Value()};
  Value isNull = isAnyNull(call.arguments);
  return FieldValue{value, isNull ? isNull : constantFalse()};
}

InFlightDiagnostic UnitEmitter::wrongArity(const Call &call, unsigned expected) {
  return call.emitError() << "'" << call.name << "' takes " << expected << " arguments, got "
                          << call.operands.size();
}

Value UnitEmitter::compareOperands(const Call &call, arith::CmpIPredicate intPredicate,
                                   arith::CmpFPredicate floatPredicate) {
  if (call.isFloat)
    return builder_.create<arith::CmpFOp>(loc_, floatPredicate, call.operands[0], call.operands[1]);
  return builder_.create<arith::CmpIOp>(loc_, intPredicate, call.operands[0], call.operands[1]);
}

FailureOr<FieldValue> UnitEmitter::emitArithmetic(const Call &call) {
  if (call.operands.size() != 2)
    return wrongArity(call, 2);

  Value lhs = call.operands[0], rhs = call.operands[1];
  Value result;
  if (call.name == "add")
    result = call.isFloat ? builder_.create<arith::AddFOp>(loc_, lhs, rhs).getResult()
                          : builder_.create<arith::AddIOp>(loc_, lhs, rhs).getResult();
  else if (call.name == "subtract")
    result = call.isFloat ? builder_.create<arith::SubFOp>(loc_, lhs, rhs).getResult()
                          : builder_.create<arith::SubIOp>(loc_, lhs, rhs).getResult();
  else if (call.name == "multiply")
    result = call.isFloat ? builder_.create<arith::MulFOp>(loc_, lhs, rhs).getResult()
                          : builder_.create<arith::MulIOp>(loc_, lhs, rhs).getResult();
  else
    result = call.isFloat ? builder_.create<arith::DivFOp>(loc_, lhs, rhs).getResult()
                          : builder_.create<arith::DivSIOp>(loc_, lhs, rhs).getResult();
  return withStrictNullFlag(call, result);
}

FailureOr<FieldValue> UnitEmitter::emitComparison(const Call &call) {
  if (call.operands.size() != 2)
    return wrongArity(call, 2);

  if (call.name == "equal")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::eq, arith::CmpFPredicate::OEQ));
  if (call.name == "not_equal")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::ne, arith::CmpFPredicate::ONE));
  if (call.name == "lt")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::slt, arith::CmpFPredicate::OLT));
  if (call.name == "lte")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::sle, arith::CmpFPredicate::OLE));
  if (call.name == "gt")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::sgt, arith::CmpFPredicate::OGT));
  return withStrictNullFlag(
      call, compareOperands(call, arith::CmpIPredicate::sge, arith::CmpFPredicate::OGE));
}

// Substrait's `between` is inclusive at both ends and strict in all three
// arguments, so it is a pair of comparisons rather than an `and`.
FailureOr<FieldValue> UnitEmitter::emitBetween(const Call &call) {
  if (call.operands.size() != 3)
    return wrongArity(call, 3);

  Value value = call.operands[0], low = call.operands[1], high = call.operands[2];
  Value atLeast, atMost;
  if (call.isFloat) {
    atLeast = builder_.create<arith::CmpFOp>(loc_, arith::CmpFPredicate::OGE, value, low);
    atMost = builder_.create<arith::CmpFOp>(loc_, arith::CmpFPredicate::OLE, value, high);
  } else {
    atLeast = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sge, value, low);
    atMost = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sle, value, high);
  }
  return withStrictNullFlag(call, builder_.create<arith::AndIOp>(loc_, atLeast, atMost));
}

FailureOr<FieldValue> UnitEmitter::emitNot(const Call &call) {
  if (call.operands.size() != 1)
    return wrongArity(call, 1);
  return withStrictNullFlag(call, negate(call.operands[0]));
}

// `and` and `or` are the two that are not strict. A false beside a NULL
// settles an `and`, and a true settles an `or`, so the NULL cannot change the
// answer and does not reach it.
FailureOr<FieldValue> UnitEmitter::emitAndOr(const Call &call) {
  if (call.arguments.empty())
    return call.emitError() << "'" << call.name << "' takes at least one argument, got none";

  bool isAnd = call.name == "and";
  // The value that settles the answer on its own, known for certain.
  auto settles = [&](const FieldValue &argument) -> Value {
    Value known = isAnd ? negate(argument.payload) : argument.payload;
    if (!argument.nullable())
      return known;
    return builder_.create<arith::AndIOp>(loc_, known, negate(argument.isNull));
  };

  FieldValue result = call.arguments.front();
  for (const FieldValue &next : ArrayRef<FieldValue>(call.arguments).drop_front()) {
    if (!result.nullable() && !next.nullable()) {
      Value both =
          isAnd ? builder_.create<arith::AndIOp>(loc_, result.payload, next.payload).getResult()
                : builder_.create<arith::OrIOp>(loc_, result.payload, next.payload).getResult();
      result = FieldValue{both, Value()};
      continue;
    }

    Value settled = builder_.create<arith::OrIOp>(loc_, settles(result), settles(next));
    Value isNull = builder_.create<arith::AndIOp>(loc_, isAnyNull({result, next}), negate(settled));
    // Settled decides the answer: false for `and`, true for `or`. Where
    // nothing settles it and nothing is NULL, both arguments are known.
    Value payload =
        isAnd ? builder_
                    .create<arith::AndIOp>(
                        loc_, builder_.create<arith::AndIOp>(loc_, result.payload, next.payload),
                        negate(settled))
                    .getResult()
              : builder_
                    .create<arith::OrIOp>(
                        loc_, builder_.create<arith::OrIOp>(loc_, result.payload, next.payload),
                        settled)
                    .getResult();
    result = FieldValue{payload, isNull};
  }

  if (!call.resultNullable)
    return FieldValue{result.payload, Value()};
  return FieldValue{result.payload, result.nullable() ? result.isNull : constantFalse()};
}

FailureOr<FieldValue> UnitEmitter::emitCall(CallOp callOp) {
  auto functionOp = planSymbols_.lookup<FunctionOp>(callOp.getCallee());
  if (!functionOp)
    return callOp.emitError() << "callee is not declared in this plan";

  // Substrait spells a function as a name and the signature it resolved
  // against. The name says what to compute; the operand types already say
  // what to compute it on, so the signature is not read back.
  StringRef key = functionOp.getName();
  SmallVector<FieldValue> arguments = llvm::map_to_vector(
      callOp.getArguments(), [&](Value operand) { return bindings_.lookup(operand); });
  SmallVector<Value> operands =
      llvm::map_to_vector(arguments, [](const FieldValue &value) { return value.payload; });
  Call call{callOp,
            key.take_front(key.find(':')),
            arguments,
            operands,
            isa<NullableType>(callOp.getResult().getType()),
            !operands.empty() && isa<FloatType>(operands.front().getType())};

  StringRef name = call.name;
  if (name == "add" || name == "subtract" || name == "multiply" || name == "divide")
    return emitArithmetic(call);
  if (name == "equal" || name == "not_equal" || name == "lt" || name == "lte" || name == "gt" ||
      name == "gte")
    return emitComparison(call);
  if (name == "between")
    return emitBetween(call);
  if (name == "not")
    return emitNot(call);
  if (name == "and" || name == "or")
    return emitAndOr(call);
  return callOp.emitError() << "no lowering for the function '" << key << "'";
}

FailureOr<FieldValue> UnitEmitter::emitCast(CastOp castOp) {
  FieldValue input = bindings_.lookup(castOp.getInput());
  Type from = payloadType(castOp.getInput().getType());
  Type to = payloadType(castOp.getResult().getType());

  Value payload = input.payload;
  if (from != to) {
    auto fromInt = dyn_cast<IntegerType>(from);
    auto toInt = dyn_cast<IntegerType>(to);
    auto fromFloat = dyn_cast<FloatType>(from);
    auto toFloat = dyn_cast<FloatType>(to);

    if (fromInt && toInt && toInt.getWidth() > fromInt.getWidth())
      payload = builder_.create<arith::ExtSIOp>(loc_, to, payload);
    else if (fromInt && toFloat)
      payload = builder_.create<arith::SIToFPOp>(loc_, to, payload);
    else if (fromFloat && toFloat && toFloat.getWidth() > fromFloat.getWidth())
      payload = builder_.create<arith::ExtFOp>(loc_, to, payload);
    else
      // Narrowing is where a cast can fail, and its failure behaviour has to
      // be honoured rather than assumed away.
      return castOp.emitError() << "no lowering for a cast from " << castOp.getInput().getType()
                                << " to " << castOp.getResult().getType();
  }

  if (!isa<NullableType>(castOp.getResult().getType()))
    return FieldValue{payload, Value()};
  return FieldValue{payload, input.nullable() ? input.isNull : constantFalse()};
}

SmallVector<Type> UnitEmitter::packedIfThenResultTypes(IfThenOp ifThenOp) {
  Type resultType = ifThenOp.getResult().getType();
  SmallVector<Type> types{payloadType(resultType)};
  if (isa<NullableType>(resultType))
    types.push_back(builder_.getI1Type());
  return types;
}

SmallVector<Value> UnitEmitter::packIfThenResult(IfThenOp ifThenOp, FieldValue value) {
  SmallVector<Value> packed{value.payload};
  if (isa<NullableType>(ifThenOp.getResult().getType()))
    packed.push_back(value.nullable() ? value.isNull : constantFalse());
  return packed;
}

FailureOr<SmallVector<Value>> UnitEmitter::emitClause(IfThenOp ifThenOp, unsigned clause) {
  if (clause == ifThenOp.getNumClauses()) {
    FailureOr<FieldValue> otherwise = emitScalarRegion(ifThenOp.getOtherwise(), {});
    if (failed(otherwise))
      return failure();
    return packIfThenResult(ifThenOp, *otherwise);
  }

  FailureOr<FieldValue> condition = emitScalarRegion(ifThenOp.getCondition(clause), {});
  if (failed(condition))
    return failure();

  // A NULL condition does not hold, exactly as a filter's does not.
  auto ifOp = builder_.create<scf::IfOp>(loc_, packedIfThenResultTypes(ifThenOp),
                                         trueAndNotNull(*condition),
                                         /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(builder_);

    builder_.setInsertionPointToStart(ifOp.thenBlock());
    FailureOr<FieldValue> taken = emitScalarRegion(ifThenOp.getValue(clause), {});
    if (failed(taken))
      return failure();
    builder_.create<scf::YieldOp>(loc_, packIfThenResult(ifThenOp, *taken));

    builder_.setInsertionPointToStart(ifOp.elseBlock());
    FailureOr<SmallVector<Value>> rest = emitClause(ifThenOp, clause + 1);
    if (failed(rest))
      return failure();
    builder_.create<scf::YieldOp>(loc_, *rest);
  }
  return SmallVector<Value>(ifOp.getResults());
}

// The arms are regions so that only the ones reached are evaluated, which is
// what nesting them in `scf.if` keeps.
FailureOr<FieldValue> UnitEmitter::emitIfThen(IfThenOp ifThenOp) {
  FailureOr<SmallVector<Value>> packed = emitClause(ifThenOp, 0);
  if (failed(packed))
    return failure();
  bool resultNullable = isa<NullableType>(ifThenOp.getResult().getType());
  return FieldValue{(*packed)[0], resultNullable ? (*packed)[1] : Value()};
}

FailureOr<FieldValue> UnitEmitter::emitOp(Operation *op) {
  if (auto literalOp = dyn_cast<LiteralOp>(op))
    return FieldValue{constantOf(cast<TypedAttr>(literalOp.getValue())), Value()};

  if (auto nullOp = dyn_cast<NullOp>(op))
    return FieldValue{zeroOf(payloadType(nullOp.getResult().getType())), constantTrue()};

  if (auto callOp = dyn_cast<CallOp>(op))
    return emitCall(callOp);

  if (auto castOp = dyn_cast<CastOp>(op))
    return emitCast(castOp);

  if (auto ifThenOp = dyn_cast<IfThenOp>(op))
    return emitIfThen(ifThenOp);

  return op->emitError() << "no lowering for this operation";
}

FailureOr<SmallVector<FieldValue>> UnitEmitter::emitRegion(Region &region,
                                                           ArrayRef<FieldValue> inputs) {
  DenseMap<Value, FieldValue> enclosing = bindings_;
  auto restore = llvm::make_scope_exit([&] { bindings_ = enclosing; });

  Block &block = region.front();
  for (auto [argument, input] : llvm::zip_equal(block.getArguments(), inputs))
    bindings_[argument] = input;

  for (Operation &op : block) {
    if (auto yieldOp = dyn_cast<YieldOp>(op))
      return llvm::map_to_vector(yieldOp.getValues(),
                                 [&](Value yielded) { return bindings_.lookup(yielded); });

    FailureOr<FieldValue> value = emitOp(&op);
    if (failed(value))
      return failure();
    bindings_[op.getResult(0)] = *value;
  }
  llvm::report_fatal_error("a verified region ends in meld.yield");
}

FailureOr<FieldValue> UnitEmitter::emitScalarRegion(Region &region, ArrayRef<FieldValue> inputs) {
  FailureOr<SmallVector<FieldValue>> values = emitRegion(region, inputs);
  if (failed(values))
    return failure();
  // Checked in release too: the verifier settles this, so a violation is a
  // bug here rather than in the input, and reading a value that is not there
  // is worse than stopping.
  if (values->size() != 1)
    llvm::report_fatal_error("a verified region of this shape yields one value");
  return values->front();
}

//===----------------------------------------------------------------------===//
// The pipeline
//===----------------------------------------------------------------------===//

FailureOr<SmallVector<Operation *>> UnitEmitter::collectPipeline(RootOp rootOp) {
  auto yieldOp = cast<YieldOp>(rootOp.getBody().front().getTerminator());
  SmallVector<Operation *> pipeline;

  Value relation = yieldOp.getValues().front();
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
    // through but what the rows add up to, and the loop carries it.
    if (auto found = dyn_cast<AggregateOp>(definingOp); found && pipeline.empty()) {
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
      if (!grouped())
        return updateAccumulators(row, carried);
      // The table holds what a grouped aggregation has worked out so far,
      // so the loop has nothing to carry from one row to the next.
      if (failed(emitGroupUpdate(row)))
        return failure();
      return SmallVector<Value>{};
    }

    // On a GPU the row is claimed here and the loop carries nothing; on the
    // CPU it is what the loop carries, and carrying the next one on is how
    // a kept row is told from a dropped one.
    Value outputRow = onGpu() ? claimOutputRow() : carried.front();
    for (auto [column, fieldType] : llvm::enumerate(outputFieldTypes_))
      storeField(outputTable_, column, fieldType, outputRow, row[column]);
    if (onGpu())
      return SmallVector<Value>{};
    return SmallVector<Value>{builder_.create<arith::AddIOp>(loc_, outputRow, constantIndex(1))};
  }

  if (auto projectOp = dyn_cast<ProjectOp>(pipeline[stage])) {
    FailureOr<SmallVector<FieldValue>> projected = emitRegion(projectOp.getExpressions(), row);
    if (failed(projected))
      return failure();
    return emitStage(pipeline, stage + 1, *projected, carried);
  }

  auto filterOp = cast<FilterOp>(pipeline[stage]);
  FailureOr<FieldValue> condition = emitScalarRegion(filterOp.getCondition(), row);
  if (failed(condition))
    return failure();

  // A row is kept when the condition is true, so a NULL condition drops it.
  // Dropping it means carrying the state on unchanged.
  auto ifOp = builder_.create<scf::IfOp>(loc_, carried.getTypes(), trueAndNotNull(*condition),
                                         /*withElseRegion=*/true);
  bool ok = true;
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    FailureOr<SmallVector<Value>> advanced = emitStage(pipeline, stage + 1, row, carried);
    if (failed(advanced))
      ok = false;
    else
      yieldState(*advanced);

    builder_.setInsertionPointToStart(ifOp.elseBlock());
    yieldState(carried);
  }
  if (!ok)
    return failure();
  return SmallVector<Value>(ifOp.getResults());
}

//===----------------------------------------------------------------------===//
// Aggregation
//===----------------------------------------------------------------------===//

LogicalResult UnitEmitter::collectAccumulators(AggregateOp aggregate) {
  auto keysYield = cast<YieldOp>(aggregate.getKeys().front().getTerminator());
  groupKeys_ = keysYield.getValues().size();

  // A row's keys are handed to the runtime as a word each, with the NULLs
  // among them in a word of bits, which is what sets the ceiling.
  if (groupKeys_ > static_cast<unsigned>(meldMaxGroupKeys))
    return aggregate.emitError() << "no lowering for a grouped aggregation of more than "
                                 << meldMaxGroupKeys << " keys";

  auto measuresYield = cast<YieldOp>(aggregate.getMeasures().front().getTerminator());

  for (Value yielded : measuresYield.getValues()) {
    auto measureOp = cast<MeasureOp>(yielded.getDefiningOp());
    auto functionOp = planSymbols_.lookup<FunctionOp>(measureOp.getCallee());
    if (!functionOp)
      return measureOp.emitError() << "callee is not declared in this plan";

    StringRef key = functionOp.getName();
    StringRef name = key.take_front(key.find(':'));

    std::optional<AggregateKind> kind = aggregateKindOf(key);
    if (!kind)
      return measureOp.emitError() << "no lowering for the aggregate function '" << key << "'";

    Accumulator accumulator;
    accumulator.kind = *kind;
    accumulator.payload = payloadType(measureOp.getResult().getType());
    accumulator.hasArgument = !measureOp.getArguments().empty();

    if (measureOp.getInvocation() == AggregateInvocation::Distinct)
      return measureOp.emitError() << "no lowering for a distinct aggregate yet";

    if (accumulator.kind != AggregateKind::Count && !accumulator.hasArgument)
      return measureOp.emitError() << "'" << name << "' has nothing to aggregate";

    if (accumulator.kind != AggregateKind::Count &&
        payloadType(measureOp.getArguments().front().getType()) != accumulator.payload)
      return measureOp.emitError()
             << "no lowering for '" << name << "' answering in a type other than its argument's";

    // A group keeps its running total in the output column and the flag
    // saying whether it has seen a row in that column's validity bit, so
    // a measure that needs the flag needs a column with one. That is not
    // only where to put it: a group every row of which was NULL has no
    // total, and a column admitting no NULL cannot answer with one.
    if (grouped() && accumulator.tracksSeen() &&
        !isa<NullableType>(measureOp.getResult().getType()))
      return measureOp.emitError()
             << "no lowering for a grouped '" << name << "' answering in a type admitting no NULL";

    // A group's running total is written over at every row of the group,
    // and a boolean is a bit of a bitmap, which the unit can set and not
    // clear. Nothing Meld can add up answers in one anyway.
    if (grouped() && isBitPacked(accumulator.payload))
      return measureOp.emitError()
             << "no lowering for a grouped '" << name << "' answering in a boolean";

    // Every lane of a launch folds into one table, so a fold is one
    // atomic on the group's slot, and the narrowest a card has is a
    // 32-bit word.
    if (grouped() && onGpu() && accumulator.payload.getIntOrFloatBitWidth() < 32)
      return measureOp.emitError() << "no lowering on a GPU for a grouped '" << name
                                   << "' answering in fewer than 32 bits";

    accumulators_.push_back(accumulator);
  }
  return success();
}

SmallVector<Value> UnitEmitter::initialAccumulators() {
  SmallVector<Value> initial;
  for (const Accumulator &accumulator : accumulators_) {
    initial.push_back(zeroOf(accumulator.payload));
    if (accumulator.tracksSeen())
      initial.push_back(constantFalse());
  }
  return initial;
}

Value UnitEmitter::identityOf(const Accumulator &accumulator) {
  Type payload = accumulator.payload;
  bool wantLeast = accumulator.kind == AggregateKind::Min;

  if (auto floatType = dyn_cast<FloatType>(payload)) {
    if (accumulator.kind != AggregateKind::Min && accumulator.kind != AggregateKind::Max)
      return zeroOf(payload);
    return constantOf(builder_.getFloatAttr(
        floatType, APFloat::getInf(floatType.getFloatSemantics(), /*Negative=*/!wantLeast)));
  }

  auto intType = cast<IntegerType>(payload);
  if (accumulator.kind != AggregateKind::Min && accumulator.kind != AggregateKind::Max)
    return zeroOf(payload);
  APInt far = wantLeast ? APInt::getSignedMaxValue(intType.getWidth())
                        : APInt::getSignedMinValue(intType.getWidth());
  return constantOf(builder_.getIntegerAttr(intType, far));
}

Value UnitEmitter::measureCounts(const Accumulator &accumulator, FieldValue value) {
  // A NULL is not a value, so it changes nothing: not the running value, and
  // not whether one has been seen.
  if (!accumulator.hasArgument || !value.nullable())
    return constantTrue();
  return negate(value.isNull);
}

SmallVector<Value> UnitEmitter::foldAccumulator(const Accumulator &accumulator, ValueRange state,
                                                FieldValue value) {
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
func::FuncOp UnitEmitter::foldAccumulatorFunc(const Accumulator &accumulator) {
  Type payload = accumulator.payload;
  bool tracksSeen = accumulator.tracksSeen();

  std::string name = accumulatorFolderPrefix.str();
  name += aggregateKindName(accumulator.kind);
  name += "_";
  llvm::raw_string_ostream(name) << payload;

  if (auto existing = module_.lookupSymbol<func::FuncOp>(name))
    return existing;

  MLIRContext *context = builder_.getContext();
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

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp = moduleBuilder.create<func::FuncOp>(
      loc, name, moduleBuilder.getFunctionType(argumentTypes, resultTypes));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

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
    candidate = builder_.create<arith::AddIOp>(loc_, running, oneOf(payload));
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

  SmallVector<Value> updated{builder_.create<arith::SelectOp>(loc_, counts, candidate, running)};
  if (tracksSeen)
    updated.push_back(builder_.create<arith::OrIOp>(loc_, seen, counts));

  builder_.create<func::ReturnOp>(loc_, updated);
  return funcOp;
}

FailureOr<SmallVector<FieldValue>> UnitEmitter::measureArguments(ArrayRef<FieldValue> row) {
  // The measures region computes what the measures are over, and the
  // measures themselves stand in it as the folds to perform.
  DenseMap<Value, FieldValue> enclosing = bindings_;
  auto restore = llvm::make_scope_exit([&] { bindings_ = enclosing; });

  Block &block = aggregateOp_.getMeasures().front();
  for (auto [argument, input] : llvm::zip_equal(block.getArguments(), row))
    bindings_[argument] = input;

  DenseMap<Value, FieldValue> arguments;
  for (Operation &op : block) {
    if (auto measureOp = dyn_cast<MeasureOp>(op)) {
      arguments[measureOp.getResult()] = measureOp.getArguments().empty()
                                             ? FieldValue{}
                                             : bindings_.lookup(measureOp.getArguments().front());
      continue;
    }
    if (isa<YieldOp>(op))
      break;
    FailureOr<FieldValue> value = emitOp(&op);
    if (failed(value))
      return failure();
    bindings_[op.getResult(0)] = *value;
  }

  auto measuresYield = cast<YieldOp>(block.getTerminator());
  return llvm::map_to_vector(measuresYield.getValues(),
                             [&](Value yielded) { return arguments.lookup(yielded); });
}

FailureOr<SmallVector<Value>> UnitEmitter::updateAccumulators(ArrayRef<FieldValue> row,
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

FieldValue UnitEmitter::finishAccumulator(const Accumulator &accumulator, ValueRange state) {
  if (!accumulator.tracksSeen())
    return FieldValue{state[0], Value()};
  // SUM, MIN and MAX of no rows at all are NULL, not zero.
  return FieldValue{state[0], negate(state[1])};
}

void UnitEmitter::storeAggregate(ValueRange carried) {
  // Every GPU lane arrives at running totals of its own and leaves them as
  // a row, exactly as every CPU chunk does. The runtime folds all of those
  // rows into the one the plan asked for, however many threads left them.
  Value row = onGpu() ? claimOutputRow() : constantIndex(0);
  unsigned position = 0;
  for (auto [column, accumulator] : llvm::enumerate(accumulators_)) {
    unsigned width = accumulator.tracksSeen() ? 2 : 1;
    storeField(outputTable_, column, outputFieldTypes_[column], row,
               finishAccumulator(accumulator, carried.slice(position, width)));
    position += width;
  }
  if (!onGpu())
    builder_.create<LLVM::StoreOp>(loc_, constantI64(1), outputRowsPointer_);
}

//===----------------------------------------------------------------------===//
// Grouping
//===----------------------------------------------------------------------===//

LLVM::LLVMFuncOp UnitEmitter::runtimeFunction(StringRef name, Type result,
                                              ArrayRef<Type> arguments) {
  auto module = builder_.getBlock()->getParentOp()->getParentOfType<ModuleOp>();
  if (auto declared = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return declared;

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(module.getBody());
  return builder_.create<LLVM::LLVMFuncOp>(loc_, name,
                                           LLVM::LLVMFunctionType::get(result, arguments));
}

Value UnitEmitter::keyBuffer(size_t words) {
  // Never nothing: an aggregation with no measures still hands the call a
  // pointer, and a buffer of no words is one nothing is read through.
  Value count = constantI64(std::max<int64_t>(static_cast<int64_t>(words), 1));
  return builder_.create<LLVM::AllocaOp>(loc_, LLVM::LLVMPointerType::get(builder_.getContext()),
                                         builder_.getI64Type(), count);
}

FieldValue UnitEmitter::canonicalKey(FieldValue key) {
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
  Value quietNan =
      constantOf(builder_.getFloatAttr(floatType, APFloat::getQNaN(floatType.getFloatSemantics())));
  Value signless = builder_.create<arith::AddFOp>(loc_, key.payload, zeroOf(floatType));
  return FieldValue{builder_.create<arith::SelectOp>(loc_, isNan, quietNan, signless), key.isNull};
}

Value UnitEmitter::valueBits(Value payload) {
  Type i64 = builder_.getI64Type();
  if (auto floatType = dyn_cast<FloatType>(payload.getType()))
    payload = builder_.create<arith::BitcastOp>(loc_, builder_.getIntegerType(floatType.getWidth()),
                                                payload);
  if (payload.getType() == i64)
    return payload;
  return builder_.create<arith::ExtUIOp>(loc_, i64, payload);
}

Value UnitEmitter::packWords(Value buffer, ArrayRef<FieldValue> values) {
  // A buffer of no words is one nothing is written to, and nothing is the
  // NULL of nothing either.
  if (values.empty())
    return constantI64(0);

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
func::FuncOp UnitEmitter::packWordsFunc(ArrayRef<FieldValue> values) {
  MLIRContext *context = builder_.getContext();
  Type i1 = builder_.getI1Type();
  Type i64 = builder_.getI64Type();
  Type pointer = LLVM::LLVMPointerType::get(context);

  // Which word a value goes in is where it stands among them, so the
  // types in order are the whole of what tells two packings apart.
  std::string name = wordPackerPrefix.str();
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

  if (auto existing = module_.lookupSymbol<func::FuncOp>(name))
    return existing;

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp = moduleBuilder.create<func::FuncOp>(
      loc, name, moduleBuilder.getFunctionType(argumentTypes, {i64}));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

  Value buffer = entry->getArgument(0);
  unsigned argument = 1;

  Value nulls = constantI64(0);
  for (auto [position, value] : llvm::enumerate(values)) {
    Value payload = entry->getArgument(argument++);
    Value at =
        builder_.create<LLVM::GEPOp>(loc_, pointer, i64, buffer, ValueRange{constantI64(position)});
    builder_.create<LLVM::StoreOp>(loc_, valueBits(payload), at);

    if (!value.nullable())
      continue;
    Value bit = builder_.create<arith::ShLIOp>(
        loc_, builder_.create<arith::ExtUIOp>(loc_, i64, entry->getArgument(argument++)),
        constantI64(position));
    nulls = builder_.create<arith::OrIOp>(loc_, nulls, bit);
  }

  builder_.create<func::ReturnOp>(loc_, nulls);
  return funcOp;
}

LogicalResult UnitEmitter::emitGroupUpdate(ArrayRef<FieldValue> row) {
  FailureOr<SmallVector<FieldValue>> keys = emitRegion(aggregateOp_.getKeys(), row);
  if (failed(keys))
    return failure();
  for (FieldValue &key : *keys)
    key = canonicalKey(key);

  FailureOr<SmallVector<FieldValue>> arguments = measureArguments(row);
  if (failed(arguments))
    return failure();

  // Which slot a row's keys belong in is a question about memory: probing
  // a table, and claiming a slot in it if this is the group's first row.
  // Nothing in it depends on the plan, so the runtime answers it, and all
  // the unit says is what the keys came to — a word each, and which of
  // them are NULL.
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Type i64 = builder_.getI64Type();
  LLVM::LLVMFuncOp find = runtimeFunction("meld_group_slot", i64, {pointer, pointer, i64, pointer});

  Value keyNulls = packWords(keyWords_, *keys);
  auto callOp = builder_.create<LLVM::CallOp>(
      loc_, find, ValueRange{groupTable_, keyWords_, keyNulls, measureIdentities_});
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
  // into, so writing "this row counted" at every row leaves behind
  // whether any row did.
  for (auto [measure, accumulator] : llvm::enumerate(accumulators_)) {
    unsigned column = groupKeys_ + measure;
    Type fieldType = outputFieldTypes_[column];
    FieldValue argument = (*arguments)[measure];

    // One table, shared by every lane of a launch, so a fold that reads
    // and writes back is a fold another lane can be halfway through.
    if (onGpu()) {
      foldGroupAtomically(accumulator, column, slot, argument);
      continue;
    }

    SmallVector<Value> state{
        loadPayload(outputTable_, constantIndex(column), payloadType(fieldType), slot)};
    if (accumulator.tracksSeen())
      state.push_back(constantTrue());

    SmallVector<Value> folded = foldAccumulator(accumulator, state, argument);
    storeField(outputTable_, column, fieldType, slot,
               FieldValue{folded[0], negate(measureCounts(accumulator, argument))});
  }
  return success();
}

LLVM::AtomicBinOp UnitEmitter::atomicFold(const Accumulator &accumulator) {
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

void UnitEmitter::foldGroupAtomically(const Accumulator &accumulator, unsigned column, Value slot,
                                      FieldValue value) {
  // A count is the one measure with no value of its own to fold. What it
  // folds is one, at every row it counts, which the fold then treats as
  // any other contribution.
  Value contribution =
      accumulator.kind == AggregateKind::Count ? oneOf(accumulator.payload) : value.payload;
  bool nullable = isa<NullableType>(outputFieldTypes_[column]);
  builder_.create<func::CallOp>(loc_, foldGroupAtomicallyFunc(accumulator, nullable),
                                ValueRange{outputTable_, constantIndex(column), slot, contribution,
                                           measureCounts(accumulator, value)});
}

// Resulting function signature, where the name says which atomic folds and
// whether the measure admits NULL:
//   @meld_fold_group_fminimum_nullable_f64(%arg0: !llvm.ptr, %arg1: index, %arg2: index,
//                                          %arg3: f64, %arg4: i1)
//
// Two measures that fold the same way share it: a SUM of i64 and a COUNT
// both add into an i64 from zero, so both are @meld_fold_group_add_i64.
func::FuncOp UnitEmitter::foldGroupAtomicallyFunc(const Accumulator &accumulator, bool nullable) {
  Type payload = accumulator.payload;
  LLVM::AtomicBinOp operation = atomicFold(accumulator);

  std::string name = groupFolderPrefix.str() + LLVM::stringifyAtomicBinOp(operation).str() + "_";
  if (nullable)
    name += "nullable_";
  llvm::raw_string_ostream(name) << payload;

  if (auto existing = module_.lookupSymbol<func::FuncOp>(name))
    return existing;

  MLIRContext *context = builder_.getContext();
  Type i1 = builder_.getI1Type();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(context);

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(context);
  auto funcOp = moduleBuilder.create<func::FuncOp>(
      loc, name, moduleBuilder.getFunctionType({pointer, indexType, indexType, payload, i1}, {}));
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  llvm::SaveAndRestore<Location> sharedLoc(loc_, loc);

  Value table = entry->getArgument(0);
  Value column = entry->getArgument(1);
  Value slot = entry->getArgument(2);
  Value contribution = entry->getArgument(3);
  Value counts = entry->getArgument(4);

  // A row the measure does not count folds the aggregate's identity in
  // rather than branching around the fold: folding an identity leaves a
  // running total as it was, which is what a NULL is to do to it.
  Value folded =
      builder_.create<arith::SelectOp>(loc_, counts, contribution, identityOf(accumulator));
  builder_.create<LLVM::AtomicRMWOp>(loc_, operation, payloadPointer(table, column, payload, slot),
                                     folded, LLVM::AtomicOrdering::monotonic);

  // Whether the group has seen a value is the measure's own validity bit,
  // and a bit is only ever set into: a row that counts says so, a row
  // that does not leaves the bit as it found it.
  if (nullable)
    storeBit(validityPointer(table, column), slot, counts);

  builder_.create<func::ReturnOp>(loc_);
  return funcOp;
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
  outputFieldTypes_ = llvm::to_vector(rootOp.getRelationType().getFieldTypes());

  if (aggregateOp_ && failed(collectAccumulators(aggregateOp_)))
    return failure();

  Value start = arguments[0], stride = arguments[1], numRows = arguments[2];
  Value inputTable = arguments[3];
  outputTable_ = arguments[4];
  outputRowsPointer_ = arguments[5];

  // A grouped aggregation reads its output buffers as a hash table, and
  // what it takes to read them that way follows the columns: one pointer,
  // which the unit hands to the runtime unread.
  if (grouped()) {
    groupTable_ = loadBufferPointer(
        outputTable_, constantIndex(outputFieldTypes_.size() * ExecutionUnitABI::pointersPerColumn +
                                    ExecutionUnitABI::groupTablePointerOffset));
    keyWords_ = keyBuffer(groupKeys_);

    // Where every measure of a new group starts. It is the same at every
    // row, so it is written once here and read by the claim below.
    measureIdentities_ = keyBuffer(accumulators_.size());
    packWords(measureIdentities_,
              llvm::map_to_vector(accumulators_, [&](const Accumulator &accumulator) {
                return FieldValue{identityOf(accumulator), Value()};
              }));
  }

  auto [firstRow, rowStride] = threadRows(start, stride);
  Type index = builder_.getIndexType();
  Value lower = builder_.create<arith::IndexCastOp>(loc_, index, firstRow);
  Value upper = builder_.create<arith::IndexCastOp>(loc_, index, numRows);
  Value step = builder_.create<arith::IndexCastOp>(loc_, index, rowStride);

  // What the loop carries is the running totals, or where the next row
  // goes, or nothing at all: nothing on a GPU, because a lane claims each
  // row as it writes it, and nothing when the aggregation groups, because
  // the table is where the totals are. Either way a filter that drops a
  // row passes the state on untouched.
  SmallVector<Value> initial;
  if (aggregateOp_ && !grouped())
    initial = initialAccumulators();
  else if (!aggregateOp_ && !onGpu())
    initial = SmallVector<Value>{constantIndex(0)};

  auto forOp = builder_.create<scf::ForOp>(loc_, lower, upper, step, initial);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(forOp.getBody());
    Value row = forOp.getInductionVar();

    SmallVector<FieldValue> scanned;
    for (auto [column, fieldType] : llvm::enumerate(inputFieldTypes))
      scanned.push_back(loadField(inputTable, column, fieldType, row));

    FailureOr<SmallVector<Value>> advanced =
        emitStage(*pipeline, 1, scanned, forOp.getRegionIterArgs());
    if (failed(advanced))
      return failure();
    yieldState(*advanced);
  }

  if (aggregateOp_) {
    // A unit that groups leaves its table as it stands, and says nothing
    // about how many rows it answers with. Squeezing the groups down to
    // the front of the columns is one pass over the whole table that has
    // to happen exactly once per run of the unit, which is not what the
    // body of a unit is: a kernel's every lane runs it, and a CPU thread
    // runs it once per chunk. So the runtime is called around the unit
    // rather than from inside it.
    if (grouped())
      return success();

    if (!onGpu()) {
      storeAggregate(forOp.getResults());
      return success();
    }

    // A lane with no rows to its name has nothing to contribute and says
    // so by writing nothing, which is also what keeps the number of rows
    // of running totals down to the number of rows there were. It is only
    // sound because the empty running value is the identity of every
    // combination: a sum of nothing adds nothing, a count of nothing
    // counts nothing.
    Value hasRows = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::slt, lower, upper);
    auto ifOp = builder_.create<scf::IfOp>(loc_, hasRows);
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    storeAggregate(forOp.getResults());
    return success();
  }

  // On a GPU the rows counted themselves as they were claimed.
  if (onGpu())
    return success();

  Value written =
      builder_.create<arith::IndexCastOp>(loc_, builder_.getI64Type(), forOp.getResult(0));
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
  }
  explicit ConvertMeldToExecutionUnitPass(UnitTarget target) { this->target = target; }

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
      llvm::cl::values(clEnumValN(UnitTarget::Cpu, "cpu", "One thread per chunk"),
                       clEnumValN(UnitTarget::Gpu, "gpu", "One GPU lane per stride"))};

  void runOnOperation() final;
};

void ConvertMeldToExecutionUnitPass::runOnOperation() {
  ModuleOp module = getOperation();
  OpBuilder builder(module.getContext());

  Type i64 = builder.getI64Type();
  Type pointer = LLVM::LLVMPointerType::get(builder.getContext());
  FunctionType signature = builder.getFunctionType({i64, i64, i64, pointer, pointer, pointer}, {});

  unsigned unitIndex = 0;
  for (PlanOp planOp : llvm::to_vector(module.getOps<PlanOp>())) {
    SymbolTable planSymbols(planOp);

    for (RootOp rootOp : llvm::to_vector(planOp.getBody().getOps<RootOp>())) {
      builder.setInsertionPointToEnd(module.getBody());
      auto funcOp = builder.create<func::FuncOp>(
          rootOp.getLoc(), (executionUnitPrefix + Twine(unitIndex++)).str(), signature);
      Block *entry = funcOp.addEntryBlock();

      OpBuilder bodyBuilder(entry, entry->begin());
      UnitEmitter emitter(bodyBuilder, rootOp.getLoc(), module, planSymbols, target);
      if (failed(emitter.emitRoot(rootOp, entry->getArguments())))
        return signalPassFailure();
      bodyBuilder.create<func::ReturnOp>(rootOp.getLoc());
    }

    planOp.erase();
  }
}

} // namespace

std::unique_ptr<Pass> mlir::meld::createConvertMeldToExecutionUnitPass(UnitTarget target) {
  return std::make_unique<ConvertMeldToExecutionUnitPass>(target);
}
