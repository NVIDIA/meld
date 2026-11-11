//===- StringExpressions.cpp - Expressions over strings ---------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The calls of a plan over `!meld.varchar`. A string is a view of bytes
// that stay where the column holds them, so nothing here copies one.
//
//===----------------------------------------------------------------------===//

#include "RowExpressionEmitter.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;
using namespace mlir::meld;

Value RowExpressionEmitter::callStringRuntime(StringRef name, Value lhs, Value rhs) {
  Type i32 = builder_.getI32Type();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  auto [lhsBytes, lhsLength] = context_.bytesAndLength(lhs);
  auto [rhsBytes, rhsLength] = context_.bytesAndLength(rhs);
  LLVM::LLVMFuncOp callee = context_.runtimeFunction(name, i32, {pointer, i32, pointer, i32});
  return builder_
      .create<LLVM::CallOp>(loc_, callee, ValueRange{lhsBytes, lhsLength, rhsBytes, rhsLength})
      .getResult();
}

Value RowExpressionEmitter::compareStrings(Value lhs, Value rhs) {
  return callStringRuntime("meld_compare_strings", lhs, rhs);
}

// Resulting function signature:
//   @meld_equal_strings(%arg0: !llvm.struct<(ptr, i32)>, %arg1: !llvm.struct<(ptr, i32)>) -> i1
func::FuncOp RowExpressionEmitter::equalStringsFunc() {
  Type i1 = builder_.getI1Type();
  Type view = context_.stringViewType();
  return context_.emitOrLookupFunc(
      "meld_equal_strings", builder_.getFunctionType({view, view}, {i1}), [&](Block *entry) {
        Value lhs = entry->getArgument(0), rhs = entry->getArgument(1);
        Value sameLength = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq,
                                                          context_.bytesAndLength(lhs).second,
                                                          context_.bytesAndLength(rhs).second);
        auto ifOp = builder_.create<scf::IfOp>(loc_, TypeRange{i1}, sameLength,
                                               /*withElseRegion=*/true);
        {
          OpBuilder::InsertionGuard guard(builder_);
          builder_.setInsertionPointToStart(ifOp.thenBlock());
          builder_.create<scf::YieldOp>(
              loc_, ValueRange{builder_.create<arith::CmpIOp>(
                        loc_, arith::CmpIPredicate::eq, compareStrings(lhs, rhs),
                        context_.zeroOf(builder_.getI32Type()))});
          builder_.setInsertionPointToStart(ifOp.elseBlock());
          builder_.create<scf::YieldOp>(loc_, ValueRange{context_.constantFalse()});
        }
        builder_.create<func::ReturnOp>(loc_, ifOp.getResult(0));
      });
}

Value RowExpressionEmitter::equalStrings(Value lhs, Value rhs) {
  return builder_.create<func::CallOp>(loc_, equalStringsFunc(), ValueRange{lhs, rhs}).getResult(0);
}

Value RowExpressionEmitter::matchStrings(StringRef runtimeName, Value text, Value pattern) {
  return builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne,
                                        callStringRuntime(runtimeName, text, pattern),
                                        context_.zeroOf(builder_.getI32Type()));
}

// Resulting function signature, and the same of @meld_ends_with:
//   @meld_starts_with(%arg0: !llvm.struct<(ptr, i32)>, %arg1: !llvm.struct<(ptr, i32)>) -> i1
func::FuncOp RowExpressionEmitter::endsAsFunc(bool atStart) {
  Type i1 = builder_.getI1Type();
  Type i8 = builder_.getI8Type();
  Type view = context_.stringViewType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      atStart ? "meld_starts_with" : "meld_ends_with", builder_.getFunctionType({view, view}, {i1}),
      [&](Block *entry) {
        Value text = entry->getArgument(0), end = entry->getArgument(1);
        auto [textBytes, textLength] = context_.bytesAndLength(text);
        Value endLength = context_.bytesAndLength(end).second;
        Value longEnough =
            builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sge, textLength, endLength);
        auto ifOp = builder_.create<scf::IfOp>(loc_, TypeRange{i1}, longEnough,
                                               /*withElseRegion=*/true);
        {
          OpBuilder::InsertionGuard guard(builder_);
          builder_.setInsertionPointToStart(ifOp.thenBlock());
          Value first = textBytes;
          if (!atStart) {
            Value skipped = builder_.create<arith::SubIOp>(loc_, textLength, endLength);
            first = builder_.create<LLVM::GEPOp>(
                loc_, pointer, i8, textBytes,
                ValueRange{builder_.create<arith::ExtSIOp>(loc_, builder_.getI64Type(), skipped)});
          }
          // As long as `end` by construction, so only the bytes are compared.
          Value compared = compareStrings(context_.stringView(first, endLength), end);
          builder_.create<scf::YieldOp>(loc_, ValueRange{builder_.create<arith::CmpIOp>(
                                                  loc_, arith::CmpIPredicate::eq, compared,
                                                  context_.zeroOf(builder_.getI32Type()))});
          builder_.setInsertionPointToStart(ifOp.elseBlock());
          builder_.create<scf::YieldOp>(loc_, ValueRange{context_.constantFalse()});
        }
        builder_.create<func::ReturnOp>(loc_, ifOp.getResult(0));
      });
}

Value RowExpressionEmitter::endsAs(Value text, Value end, bool atStart) {
  return builder_.create<func::CallOp>(loc_, endsAsFunc(atStart), ValueRange{text, end})
      .getResult(0);
}

// DuckDB's `substring` without a count takes as many characters as it can
// hold a count of, which is every one there is.
FieldValue RowExpressionEmitter::emitSubstring(const Call &call) {
  Type i32 = builder_.getI32Type(), i64 = builder_.getI64Type();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  auto widened = [&](Value position) -> Value {
    if (position.getType() == i64)
      return position;
    return builder_.create<arith::ExtSIOp>(loc_, i64, position);
  };
  auto [bytes, length] = context_.bytesAndLength(call.operands[0]);
  Value offset = widened(call.operands[1]);
  Value count = call.operands.size() == 3
                    ? widened(call.operands[2])
                    : context_.constantOf(builder_.getI64IntegerAttr(UINT32_MAX));

  LLVM::LLVMFuncOp callee =
      context_.runtimeFunction("meld_substring", i64, {pointer, i32, i64, i64});
  Value picked =
      builder_.create<LLVM::CallOp>(loc_, callee, ValueRange{bytes, length, offset, count})
          .getResult();
  Value first = builder_.create<arith::TruncIOp>(loc_, i32, picked);
  Value taken = builder_.create<arith::TruncIOp>(
      loc_, i32,
      builder_.create<arith::ShRUIOp>(loc_, picked,
                                      context_.constantOf(builder_.getI64IntegerAttr(32))));
  Value start =
      builder_.create<LLVM::GEPOp>(loc_, pointer, builder_.getI8Type(), bytes,
                                   ValueRange{builder_.create<arith::ExtSIOp>(loc_, i64, first)});
  return withStrictNullFlag(call, context_.stringView(start, taken));
}

FailureOr<FieldValue> RowExpressionEmitter::emitStringCall(const Call &call) {
  StringRef name = call.name;
  if (name == "substring")
    return emitSubstring(call);
  bool ordering = name == "lt" || name == "lte" || name == "gt" || name == "gte";
  bool matching =
      name == "like" || name == "starts_with" || name == "ends_with" || name == "contains";
  if (name != "equal" && name != "not_equal" && !ordering && name != "between" && !matching)
    return call.emitError() << "no lowering for '" << name << "' over strings";
  Type view = context_.stringViewType();
  if (!llvm::all_of(call.operands, [&](Value operand) { return operand.getType() == view; }))
    return call.emitError() << "'" << name << "' of a string and something else";

  if (matching) {
    if (call.operands.size() != 2)
      return wrongArity(call, 2);
    Value text = call.operands[0], pattern = call.operands[1];
    if (name == "like")
      return withStrictNullFlag(call, matchStrings("meld_like", text, pattern));
    if (name == "contains")
      return withStrictNullFlag(call, matchStrings("meld_contains", text, pattern));
    return withStrictNullFlag(call, endsAs(text, pattern, /*atStart=*/name == "starts_with"));
  }

  if (name == "between") {
    if (call.operands.size() != 3)
      return wrongArity(call, 3);
    Value zero = context_.zeroOf(builder_.getI32Type());
    Value atLeast = builder_.create<arith::CmpIOp>(
        loc_, arith::CmpIPredicate::sge, compareStrings(call.operands[0], call.operands[1]), zero);
    Value atMost = builder_.create<arith::CmpIOp>(
        loc_, arith::CmpIPredicate::sle, compareStrings(call.operands[0], call.operands[2]), zero);
    return withStrictNullFlag(call, builder_.create<arith::AndIOp>(loc_, atLeast, atMost));
  }

  if (call.operands.size() != 2)
    return wrongArity(call, 2);
  Value lhs = call.operands[0], rhs = call.operands[1];
  if (name == "equal")
    return withStrictNullFlag(call, equalStrings(lhs, rhs));
  if (name == "not_equal")
    return withStrictNullFlag(call, context_.negate(equalStrings(lhs, rhs)));

  arith::CmpIPredicate predicate = name == "lt"    ? arith::CmpIPredicate::slt
                                   : name == "lte" ? arith::CmpIPredicate::sle
                                   : name == "gt"  ? arith::CmpIPredicate::sgt
                                                   : arith::CmpIPredicate::sge;
  return withStrictNullFlag(
      call, builder_.create<arith::CmpIOp>(loc_, predicate, compareStrings(lhs, rhs),
                                           context_.zeroOf(builder_.getI32Type())));
}
