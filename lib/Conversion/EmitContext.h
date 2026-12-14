//===- EmitContext.h - What every emitter shares ----------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The vocabulary the emitters of a unit have in common: where code is being
// written, what machine it is for, the constants it stands on, and the
// helpers that are shared across functions rather than written out at every
// row.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_LIB_CONVERSION_EMITCONTEXT_H
#define MELD_LIB_CONVERSION_EMITCONTEXT_H

#include "meld/Conversion/AggregateFold.h"
#include "meld/Conversion/MeldToExecutionUnit.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/LiteralBuffer.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"

namespace mlir::meld {

/// What the emitters of one unit share. It is held by reference rather than
/// copied, because the location is ambient and moves: a helper shared by
/// every row is built under its own location, and every emitter writing
/// into it has to see that rather than the location of the row that first
/// asked for it.
class EmitContext : public EmitSite {
public:
  EmitContext(OpBuilder &builder, Location loc, ModuleOp module, SymbolTable &planSymbols,
              UnitTarget unitTarget, const DictionaryMap *dictionaries,
              const GroupTableChooser &chooseGroupTable, UnitLanes unitLanes = UnitLanes::Grid,
              GroupFolds groupFolds = GroupFolds::Warp)
      : builder_(builder), loc_(loc), module_(module), planSymbols_(planSymbols),
        unitTarget_(unitTarget), unitLanes_(unitLanes), groupFolds_(groupFolds),
        dictionaries_(dictionaries), chooseGroupTable_(chooseGroupTable) {}

  OpBuilder &builder() override { return builder_; }

  /// The location code is being written under. Mutable because
  /// `emitOrLookupFunc` swaps in the shared function's own location while
  /// its body is built.
  Location &loc() override { return loc_; }

  ModuleOp module() const { return module_; }

  /// The functions the plan declared, which is what a call or a measure
  /// names.
  SymbolTable &planSymbols() const { return planSymbols_; }

  bool onGpu() const { return unitTarget_ == UnitTarget::Gpu; }

  /// True when the program that links the unit provides `meld_thread_rows`
  /// and Meld must not generate it. See `UnitLanes::External`.
  bool lanesAreExternal() const { return unitLanes_ == UnitLanes::External; }

  /// True when a GPU unit's lanes add up what they fold into a group's
  /// slot across the warp first. See `GroupFolds::Warp`.
  bool foldsGroupsByWarp() const { return onGpu() && groupFolds_ == GroupFolds::Warp; }

  StringRef groupTableFor(AggregateOp aggregateOp) const { return chooseGroupTable_(aggregateOp); }
  /// The dictionary serving `domain`, or null where none is bound to it.
  const Dictionary *dictionaryFor(StringRef domain) const;

  /// The type a field is held in, which is also how Arrow stores it: a date
  /// is a day count, a timestamp a tick count, a string a view of its bytes,
  /// everything else itself.
  Type payloadType(Type fieldType) const;

  /// A string as a unit holds one: where its bytes start, and how many of
  /// them there are.
  Type stringViewType() const;
  Value stringView(Value bytes, Value length);
  std::pair<Value, Value> bytesAndLength(Value view);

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
  /// the same as a CPU thread.
  void yieldState(ValueRange state);

  /// A constant standing for `value`, made once per function and cached.
  /// It's defined at the top of the function.
  Value constantOf(TypedAttr value) override;

  /// Says that the unit being built reads its literals through `pointer`,
  /// the argument it was handed them in; the loads go at the top of the
  /// block that argument belongs to.
  void setLiteralsBuffer(Value pointer);

  /// Says that the unit being built reports what went wrong through
  /// `pointer`, the argument it was handed its status in.
  void setStatusPointer(Value pointer) { statusPointer_ = pointer; }
  Value statusPointer() const { return statusPointer_; }

  /// The value `literalOp` comes to: `value` loaded out of the unit's
  /// literal buffer rather than written into the code.
  ///
  /// A slot per literal of the plan and not per distinct value, so that
  /// where a value sits never depends on the value — which is what lets
  /// two plans alike but for their values share a unit.
  Value getLiteral(Operation *literalOp, TypedAttr value);

  /// The literals this unit reads, in the order its buffer holds them.
  ArrayRef<Attribute> literals() const { return literals_; }

  Value constantIndex(int64_t value);
  Value constantI64(int64_t value);
  Value constantTrue();
  Value constantFalse();
  Value zeroOf(Type type) override;

  /// The value one of an integer `type`: the row a count adds, and the
  /// lone bit a mask is shifted from.
  Value oneOf(Type type) override;

  Value negate(Value condition);

  /// A row or byte number as an address computation takes it. Rows are
  /// counted in `index`, which the loop and the arithmetic around it use,
  /// and LLVM's getelementptr wants a definite width.
  Value asOffset(Value indexValue);

  /// A declaration of one of the runtime's functions, added to the module
  /// the first time it is asked for.
  LLVM::LLVMFuncOp runtimeFunction(StringRef name, Type result, ArrayRef<Type> arguments);

  /// A private function named `name`, built once per module and returned as
  /// it stands on every later ask. `emitBody` is called with the builder
  /// inside the entry block and the shared location in force, and writes
  /// the terminator itself.
  func::FuncOp emitOrLookupFunc(StringRef name, FunctionType signature,
                                function_ref<void(Block *)> emitBody);

  /// Adds a declaration of the function `name` to the module, with no body,
  /// or returns the declaration if the module already has one. The function
  /// has to be provided when the module is linked.
  func::FuncOp declareOrLookupFunc(StringRef name, FunctionType signature);

private:
  OpBuilder &builder_;
  Location loc_;
  ModuleOp module_;
  SymbolTable &planSymbols_;
  UnitTarget unitTarget_;
  UnitLanes unitLanes_;
  GroupFolds groupFolds_;
  const DictionaryMap *dictionaries_;
  const GroupTableChooser &chooseGroupTable_;

  /// Constants cache, by function.
  DenseMap<std::pair<Block *, Attribute>, Value> constants_;

  /// Where the unit's literals are, where their loads go, and how much of
  /// the buffer the slots handed out so far take.
  Value literalsPointer_;
  Block *literalsEntry_ = nullptr;
  Value statusPointer_;
  int64_t literalBytes_ = 0;

  /// What the buffer holds, in slot order, and the load each literal was
  /// given, so that one read twice is loaded once.
  SmallVector<Attribute> literals_;
  DenseMap<Operation *, Value> literalValues_;
};

} // namespace mlir::meld

#endif // MELD_LIB_CONVERSION_EMITCONTEXT_H
