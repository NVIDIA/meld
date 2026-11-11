//===- RowKeys.cpp - A row's keys as the runtime is handed them -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "RowKeys.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <string>

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral packWordsPrefix = "meld_pack_words";

} // namespace

Value RowKeys::buffer(size_t words) {
  // Never nothing: a table with no keys at all still hands the call a
  // pointer, and a buffer of no words is one nothing is read through.
  Value count = context_.constantI64(std::max<int64_t>(static_cast<int64_t>(words), 1));
  return builder_.create<LLVM::AllocaOp>(loc_, LLVM::LLVMPointerType::get(builder_.getContext()),
                                         builder_.getI64Type(), count);
}

FieldValue RowKeys::canonical(FieldValue key) {
  auto floatType = dyn_cast<FloatType>(key.payload.getType());
  if (!floatType)
    return key;

  // A table asks whether two keys are the same value, which is not the
  // question floating-point equality answers: to it a NaN is not even
  // itself, and -0.0 and 0.0 are one value though their bits differ. Both
  // are the wrong way round for a key, so adding zero settles the second,
  // which leaves every other value alone, and one NaN is made to stand
  // for all of them. What is left is a key that says the same thing as
  // its bits, which is all the table compares.
  Value isNan =
      builder_.create<arith::CmpFOp>(loc_, arith::CmpFPredicate::UNO, key.payload, key.payload);
  Value quietNan = context_.constantOf(
      builder_.getFloatAttr(floatType, APFloat::getQNaN(floatType.getFloatSemantics())));
  Value signless = builder_.create<arith::AddFOp>(loc_, key.payload, context_.zeroOf(floatType));
  return FieldValue{builder_.create<arith::SelectOp>(loc_, isNan, quietNan, signless), key.isNull};
}

Value RowKeys::valueBits(Value payload) {
  Type i64 = builder_.getI64Type();
  if (auto floatType = dyn_cast<FloatType>(payload.getType()))
    payload = builder_.create<arith::BitcastOp>(loc_, builder_.getIntegerType(floatType.getWidth()),
                                                payload);
  if (payload.getType() == i64)
    return payload;
  return builder_.create<arith::ExtUIOp>(loc_, i64, payload);
}

Value RowKeys::pack(Value buffer, ArrayRef<FieldValue> values) {
  // A buffer of no words is one nothing is written to, and nothing is the
  // NULL of nothing either.
  if (values.empty())
    return context_.constantI64(0);

  SmallVector<Value> arguments{buffer};
  for (const FieldValue &value : values) {
    arguments.push_back(value.payload);
    if (value.nullable())
      arguments.push_back(value.isNull);
  }
  return builder_.create<func::CallOp>(loc_, packFunc(values), arguments).getResult(0);
}

// Resulting function signature, the buffer first and then a value and, where
// it has one, its flag:
//   @meld_pack_words_nullable_f64_i64(%arg0: !llvm.ptr, %arg1: f64, %arg2: i1,
//                                     %arg3: i64) -> i64
func::FuncOp RowKeys::packFunc(ArrayRef<FieldValue> values) {
  Type i1 = builder_.getI1Type();
  Type i64 = builder_.getI64Type();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());

  // Which word a value goes in is where it stands among them, so the
  // types in order are the whole of what tells two packings apart.
  std::string name = packWordsPrefix.str();
  llvm::raw_string_ostream nameStream(name);
  SmallVector<Type> argumentTypes{pointer};
  for (const FieldValue &value : values) {
    nameStream << "_";
    if (value.nullable())
      nameStream << "nullable_";
    if (isa<LLVM::LLVMStructType>(value.payload.getType()))
      nameStream << "view";
    else
      nameStream << value.payload.getType();

    argumentTypes.push_back(value.payload.getType());
    if (value.nullable())
      argumentTypes.push_back(i1);
  }

  return context_.emitOrLookupFunc(
      name, builder_.getFunctionType(argumentTypes, {i64}), [&](Block *entry) {
        Value buffer = entry->getArgument(0);
        unsigned argument = 1;

        Value nulls = context_.constantI64(0);
        int64_t word = 0;
        auto store = [&](function_ref<Value()> bits) {
          Value at = builder_.create<LLVM::GEPOp>(loc_, pointer, i64, buffer,
                                                  ValueRange{context_.constantI64(word++)});
          builder_.create<LLVM::StoreOp>(loc_, bits(), at);
        };
        for (auto [position, value] : llvm::enumerate(values)) {
          Value payload = entry->getArgument(argument++);
          if (isa<LLVM::LLVMStructType>(payload.getType())) {
            store([&]() -> Value {
              Value bytes =
                  builder_.create<LLVM::ExtractValueOp>(loc_, payload, ArrayRef<int64_t>{0});
              return builder_.create<LLVM::PtrToIntOp>(loc_, i64, bytes);
            });
            store([&]() -> Value {
              Value length =
                  builder_.create<LLVM::ExtractValueOp>(loc_, payload, ArrayRef<int64_t>{1});
              return builder_.create<arith::ExtUIOp>(loc_, i64, length);
            });
          } else {
            store([&] { return valueBits(payload); });
          }

          if (!value.nullable())
            continue;
          Value bit = builder_.create<arith::ShLIOp>(
              loc_, builder_.create<arith::ExtUIOp>(loc_, i64, entry->getArgument(argument++)),
              context_.constantI64(position));
          nulls = builder_.create<arith::OrIOp>(loc_, nulls, bit);
        }

        builder_.create<func::ReturnOp>(loc_, nulls);
      });
}
