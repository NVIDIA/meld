//===- EmitContext.cpp - What every emitter shares --------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "EmitContext.h"

#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;
using namespace mlir::meld;

//===----------------------------------------------------------------------===//
// Types and constants
//===----------------------------------------------------------------------===//

Type EmitContext::payloadType(Type fieldType) const {
  if (auto nullableType = dyn_cast<NullableType>(fieldType))
    fieldType = nullableType.getValueType();
  if (isa<DateType>(fieldType))
    return builder_.getI32Type();
  if (isa<TimestampType>(fieldType))
    return builder_.getI64Type();
  if (isa<DictStringType>(fieldType))
    return builder_.getI32Type();
  // A decimal is its unscaled value: 1.25 of scale 2 is held as 125.
  if (auto decimalType = dyn_cast<DecimalType>(fieldType))
    return builder_.getIntegerType(decimalType.getStorageWidth());
  if (isa<VarcharType>(fieldType))
    return stringViewType();
  return fieldType;
}

Type EmitContext::stringViewType() const {
  MLIRContext *context = builder_.getContext();
  return LLVM::LLVMStructType::getLiteral(
      context, {LLVM::LLVMPointerType::get(context), builder_.getI32Type()});
}

Value EmitContext::stringView(Value bytes, Value length) {
  Value view = builder_.create<LLVM::UndefOp>(loc_, stringViewType());
  view = builder_.create<LLVM::InsertValueOp>(loc_, view, bytes, ArrayRef<int64_t>{0});
  return builder_.create<LLVM::InsertValueOp>(loc_, view, length, ArrayRef<int64_t>{1});
}

std::pair<Value, Value> EmitContext::bytesAndLength(Value view) {
  return {builder_.create<LLVM::ExtractValueOp>(loc_, view, ArrayRef<int64_t>{0}),
          builder_.create<LLVM::ExtractValueOp>(loc_, view, ArrayRef<int64_t>{1})};
}

const Dictionary *EmitContext::dictionaryFor(StringRef domain) const {
  if (!dictionaries_)
    return nullptr;
  auto found = dictionaries_->find(domain);
  return found == dictionaries_->end() ? nullptr : found->second.get();
}

bool EmitContext::isBitPacked(Type payloadType) {
  auto intType = dyn_cast<IntegerType>(payloadType);
  return intType && intType.getWidth() == 1;
}

void EmitContext::yieldState(ValueRange state) {
  if (state.empty())
    return;
  builder_.create<scf::YieldOp>(loc_, state);
}

Value EmitContext::constantOf(TypedAttr value) {
  // Find the body of the function, which owns the constant.
  Region *body = builder_.getInsertionBlock()->getParent();
  while (!body->getParentOp()->hasTrait<OpTrait::IsIsolatedFromAbove>())
    body = body->getParentOp()->getParentRegion();
  Block *entry = &body->front();

  // The constant serves the whole function, so it takes the function's
  // location rather than that of whatever asked for it first. That also
  // leaves `arith` to name it: `%c1_i64` and `%true` say what they are,
  // which the name of the code that happens to need them would not.
  Value &cached = constants_[{entry, value}];
  if (!cached) {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(entry);
    cached = builder_.create<arith::ConstantOp>(body->getParentOp()->getLoc(), value);
  }
  return cached;
}

void EmitContext::setLiteralsBuffer(Value pointer) {
  literalsPointer_ = pointer;
  literalsEntry_ = cast<BlockArgument>(pointer).getOwner();
}

Value EmitContext::getLiteral(Operation *literalOp, TypedAttr value) {
  Value &loaded = literalValues_[literalOp];
  if (loaded)
    return loaded;

  LiteralSlot slot = literalSlotAfter(value.getType(), literalBytes_);
  literalBytes_ = slot.offset + slot.bytes;
  literals_.push_back(value);

  // At the top of the unit, which is above every loop in it. Nothing
  // writes to the buffer while a call runs, hence the invariant load.
  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(literalsEntry_);
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Type i8 = builder_.getI8Type();
  auto load = [&](Type type, int64_t offset, int64_t alignment) -> Value {
    Value at = builder_.create<LLVM::GEPOp>(loc_, pointer, i8, literalsPointer_,
                                            ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(offset)},
                                            LLVM::GEPNoWrapFlags::inbounds);
    return builder_.create<LLVM::LoadOp>(loc_, type, at,
                                         /*alignment=*/static_cast<unsigned>(alignment),
                                         /*isVolatile=*/false, /*isNonTemporal=*/false,
                                         /*isInvariant=*/true);
  };

  // A string is where its bytes are in the buffer and how many there are.
  if (isa<StringType>(value.getType())) {
    Type i32 = builder_.getI32Type();
    Value offset = load(i32, slot.offset, 4);
    Value length = load(i32, slot.offset + 4, 4);
    Value bytes = builder_.create<LLVM::GEPOp>(
        loc_, pointer, i8, literalsPointer_,
        ValueRange{builder_.create<arith::ExtUIOp>(loc_, builder_.getI64Type(), offset)});
    loaded = stringView(bytes, length);
    return loaded;
  }

  loaded = load(value.getType(), slot.offset, slot.bytes);
  return loaded;
}

Value EmitContext::constantIndex(int64_t value) { return constantOf(builder_.getIndexAttr(value)); }

Value EmitContext::constantI64(int64_t value) {
  return constantOf(builder_.getI64IntegerAttr(value));
}

Value EmitContext::constantTrue() { return constantOf(builder_.getBoolAttr(true)); }

Value EmitContext::constantFalse() { return constantOf(builder_.getBoolAttr(false)); }

Value EmitContext::zeroOf(Type type) {
  // An empty string, at no address.
  if (isa<LLVM::LLVMStructType>(type))
    return builder_.create<LLVM::ZeroOp>(loc_, type);
  if (auto floatType = dyn_cast<FloatType>(type))
    return constantOf(
        builder_.getFloatAttr(floatType, APFloat::getZero(floatType.getFloatSemantics())));
  return constantOf(builder_.getIntegerAttr(type, 0));
}

Value EmitContext::oneOf(Type type) { return constantOf(builder_.getIntegerAttr(type, 1)); }

Value EmitContext::negate(Value condition) {
  return builder_.create<arith::XOrIOp>(loc_, condition, constantTrue());
}

Value EmitContext::asOffset(Value indexValue) {
  return builder_.create<arith::IndexCastOp>(loc_, builder_.getI64Type(), indexValue);
}

//===----------------------------------------------------------------------===//
// Functions shared by every row
//===----------------------------------------------------------------------===//

LLVM::LLVMFuncOp EmitContext::runtimeFunction(StringRef name, Type result,
                                              ArrayRef<Type> arguments) {
  if (auto declared = module_.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return declared;

  // The declaration belongs to no row in particular, the same as the shared
  // functions below it, so it is not pinned to the one that first asked.
  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(builder_.getContext());
  return moduleBuilder.create<LLVM::LLVMFuncOp>(loc, name,
                                                LLVM::LLVMFunctionType::get(result, arguments));
}

func::FuncOp EmitContext::emitOrLookupFunc(StringRef name, FunctionType signature,
                                           function_ref<void(Block *)> emitBody) {
  if (auto existing = module_.lookupSymbol<func::FuncOp>(name))
    return existing;

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(builder_.getContext());
  auto funcOp = moduleBuilder.create<func::FuncOp>(loc, name, signature);
  funcOp.setPrivate();
  Block *entry = funcOp.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(entry);
  Scope shared(*this, loc);
  emitBody(entry);
  return funcOp;
}

func::FuncOp EmitContext::declareOrLookupFunc(StringRef name, FunctionType signature) {
  if (auto existing = module_.lookupSymbol<func::FuncOp>(name))
    return existing;

  OpBuilder moduleBuilder = OpBuilder::atBlockBegin(module_.getBody());
  Location loc = UnknownLoc::get(builder_.getContext());
  auto funcOp = moduleBuilder.create<func::FuncOp>(loc, name, signature);
  // MLIR requires a function without a body to have private visibility.
  // The linker still resolves the symbol.
  funcOp.setPrivate();
  return funcOp;
}
