//===- ColumnAccess.cpp - Reading and writing Arrow columns -----*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "ColumnAccess.h"

#include "meld/Codec/Reader.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

constexpr StringLiteral loadBitName = "meld_load_bit";
constexpr StringLiteral storeBitName = "meld_store_bit";
constexpr StringLiteral loadPayloadPrefix = "meld_load_payload_";
constexpr StringLiteral loadFieldPrefix = "meld_load_field_";
constexpr StringLiteral loadEncodedPrefix = "meld_load_encoded_";
constexpr StringLiteral storeFieldPrefix = "meld_store_field_";

} // namespace

//===----------------------------------------------------------------------===//
// Bits
//===----------------------------------------------------------------------===//

Value ColumnAccess::loadBit(Value bitmap, Value index) {
  return builder_.create<func::CallOp>(loc_, loadBitFunc(), ValueRange{bitmap, index}).getResult(0);
}

// Resulting function signature: @meld_load_bit(%arg0: !llvm.ptr, %arg1: index) -> i1
func::FuncOp ColumnAccess::loadBitFunc() {
  Type i1 = builder_.getI1Type();
  Type i8 = builder_.getI8Type();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      loadBitName, builder_.getFunctionType({pointer, builder_.getIndexType()}, {i1}),
      [&](Block *entry) {
        Value bitmap = entry->getArgument(0);
        Value index = entry->getArgument(1);

        Value byteIndex = builder_.create<arith::ShRUIOp>(loc_, index, context_.constantIndex(3));
        Value bytePointer = builder_.create<LLVM::GEPOp>(loc_, pointer, i8, bitmap,
                                                         ValueRange{context_.asOffset(byteIndex)});
        Value byte = builder_.create<LLVM::LoadOp>(loc_, i8, bytePointer);

        Value bitIndex = builder_.create<arith::AndIOp>(loc_, index, context_.constantIndex(7));
        Value shift = builder_.create<arith::IndexCastOp>(loc_, i8, bitIndex);
        Value shifted = builder_.create<arith::ShRUIOp>(loc_, byte, shift);
        Value bit = builder_.create<arith::TruncIOp>(loc_, i1, shifted);

        builder_.create<func::ReturnOp>(loc_, bit);
      });
}

void ColumnAccess::storeBit(Value bitmap, Value index, Value value) {
  builder_.create<func::CallOp>(loc_, storeBitFunc(), ValueRange{bitmap, index, value});
}

// Resulting function signature: @meld_store_bit(%arg0: !llvm.ptr, %arg1: index, %arg2: i1)
func::FuncOp ColumnAccess::storeBitFunc() {
  Type i1 = builder_.getI1Type();
  Type i8 = builder_.getI8Type();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      storeBitName, builder_.getFunctionType({pointer, builder_.getIndexType(), i1}, {}),
      [&](Block *entry) {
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
        if (context_.onGpu()) {
          Type i32 = builder_.getI32Type();
          Value wordIndex = builder_.create<arith::ShRUIOp>(loc_, index, context_.constantIndex(5));
          Value wordPointer = builder_.create<LLVM::GEPOp>(
              loc_, pointer, i32, bitmap, ValueRange{context_.asOffset(wordIndex)});

          Value bitIndex = builder_.create<arith::AndIOp>(loc_, index, context_.constantIndex(31));
          Value shift = builder_.create<arith::IndexCastOp>(loc_, i32, bitIndex);
          Value mask = builder_.create<arith::ShLIOp>(loc_, context_.oneOf(i32), shift);
          Value bits = builder_.create<arith::SelectOp>(loc_, value, mask, context_.zeroOf(i32));

          // A launch only ever sets bits, so where the word has the bit
          // already, or there is no bit to set, the atomic is skipped. Many
          // rows of a group set the same bit of a word 32 slots share.
          Value word = builder_.create<LLVM::LoadOp>(loc_, i32, wordPointer, /*alignment=*/4,
                                                     /*isVolatile=*/false,
                                                     /*isNonTemporal=*/false,
                                                     /*isInvariant=*/false,
                                                     /*isInvariantGroup=*/false,
                                                     LLVM::AtomicOrdering::monotonic);
          Value unset = builder_.create<arith::AndIOp>(
              loc_, bits,
              builder_.create<arith::XOrIOp>(
                  loc_, word, context_.constantOf(builder_.getIntegerAttr(i32, -1))));
          Value needed = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne, unset,
                                                        context_.zeroOf(i32));
          auto ifOp = builder_.create<scf::IfOp>(loc_, needed, /*withElseRegion=*/false);
          {
            OpBuilder::InsertionGuard guard(builder_);
            builder_.setInsertionPointToStart(ifOp.thenBlock());
            builder_.create<LLVM::AtomicRMWOp>(loc_, LLVM::AtomicBinOp::_or, wordPointer, bits,
                                               LLVM::AtomicOrdering::monotonic);
          }
          builder_.create<func::ReturnOp>(loc_);
          return;
        }
        Value byteIndex = builder_.create<arith::ShRUIOp>(loc_, index, context_.constantIndex(3));
        Value bytePointer = builder_.create<LLVM::GEPOp>(loc_, pointer, i8, bitmap,
                                                         ValueRange{context_.asOffset(byteIndex)});
        Value byte = builder_.create<LLVM::LoadOp>(loc_, i8, bytePointer);

        Value bitIndex = builder_.create<arith::AndIOp>(loc_, index, context_.constantIndex(7));
        Value shift = builder_.create<arith::IndexCastOp>(loc_, i8, bitIndex);
        Value mask = builder_.create<arith::ShLIOp>(loc_, context_.oneOf(i8), shift);
        Value bits = builder_.create<arith::SelectOp>(loc_, value, mask, context_.zeroOf(i8));
        builder_.create<LLVM::StoreOp>(loc_, builder_.create<arith::OrIOp>(loc_, byte, bits),
                                       bytePointer);
        builder_.create<func::ReturnOp>(loc_);
      });
}

//===----------------------------------------------------------------------===//
// Buffers
//===----------------------------------------------------------------------===//

Value ColumnAccess::loadBufferPointer(Value table, Value which) {
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Value slot = builder_.create<LLVM::GEPOp>(loc_, pointer, pointer, table,
                                            ValueRange{context_.asOffset(which)});
  return builder_.create<LLVM::LoadOp>(loc_, pointer, slot);
}

Value ColumnAccess::valuesPointer(Value table, Value column) {
  EmitSite::Scope scope(context_, "values");
  return loadBufferPointer(table, bufferSlot(column, ExecutionUnitABI::valuesPointerOffset));
}

Value ColumnAccess::validityPointer(Value table, Value column) {
  EmitSite::Scope scope(context_, "validity");
  return loadBufferPointer(table, bufferSlot(column, ExecutionUnitABI::validityPointerOffset));
}

Value ColumnAccess::bufferSlot(Value column, int64_t which) {
  Value slot = builder_.create<arith::MulIOp>(
      loc_, column, context_.constantIndex(ExecutionUnitABI::pointersPerColumn));
  if (which == 0)
    return slot;
  return builder_.create<arith::AddIOp>(loc_, slot, context_.constantIndex(which));
}

Value ColumnAccess::payloadPointer(Value table, Value column, Type payload, Value row) {
  return builder_.create<LLVM::GEPOp>(loc_, LLVM::LLVMPointerType::get(builder_.getContext()),
                                      payload, valuesPointer(table, column),
                                      ValueRange{context_.asOffset(row)});
}

//===----------------------------------------------------------------------===//
// Fields
//===----------------------------------------------------------------------===//

Value ColumnAccess::loadPayload(Value table, Value column, Type payload, Value row) {
  auto callOp =
      builder_.create<func::CallOp>(loc_, loadPayloadFunc(payload), ValueRange{table, column, row});
  return callOp.getResult(0);
}

// Resulting function signature:
//   @meld_load_payload_i64(%arg0: !llvm.ptr, %arg1: index, %arg2: index) -> i64
func::FuncOp ColumnAccess::loadPayloadFunc(Type payload) {
  std::string name = loadPayloadPrefix.str();
  llvm::raw_string_ostream(name) << payload;

  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      name, builder_.getFunctionType({pointer, indexType, indexType}, {payload}),
      [&](Block *entry) {
        Value table = entry->getArgument(0);
        Value column = entry->getArgument(1);
        Value row = entry->getArgument(2);

        Value loaded = EmitContext::isBitPacked(payload)
                           ? loadBit(valuesPointer(table, column), row)
                           : builder_
                                 .create<LLVM::LoadOp>(loc_, payload,
                                                       payloadPointer(table, column, payload, row))
                                 .getResult();
        builder_.create<func::ReturnOp>(loc_, loaded);
      });
}

FieldValue ColumnAccess::loadField(Value table, int64_t column, Type fieldType, Value row) {
  auto callOp = builder_.create<func::CallOp>(
      loc_, loadFieldFunc(fieldType), ValueRange{table, context_.constantIndex(column), row});
  Value isNull = isa<NullableType>(fieldType) ? callOp.getResult(1) : Value();
  return FieldValue{callOp.getResult(0), isNull};
}

// Resulting function signature:
//   @meld_load_field_nullable_i64(%arg0: !llvm.ptr, %arg1: index, %arg2: index) -> (i64, i1)
func::FuncOp ColumnAccess::loadFieldFunc(Type fieldType) {
  Type payload = context_.payloadType(fieldType);

  // Consulting the validity bitmap is the whole of what this adds, so a
  // column with no bitmap to consult is the payload loader itself.
  if (!isa<NullableType>(fieldType))
    return loadPayloadFunc(payload);

  // A date and an i32 are the same load, so they are the same function: the
  // name says what is read, not what the plan called it.
  std::string name = loadFieldPrefix.str() + "nullable_";
  llvm::raw_string_ostream(name) << payload;

  Type i1 = builder_.getI1Type();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      name, builder_.getFunctionType({pointer, indexType, indexType}, {payload, i1}),
      [&](Block *entry) {
        Value table = entry->getArgument(0);
        Value column = entry->getArgument(1);
        Value row = entry->getArgument(2);
        Value loaded = loadPayload(table, column, payload, row);
        builder_.create<func::ReturnOp>(loc_, ValueRange{loaded, isNullAt(table, column, row)});
      });
}

Value ColumnAccess::isNullAt(Value table, Value column, Value row) {
  // Arrow leaves out a validity bitmap whose every bit is set, and the
  // runtime passes a null pointer in its place. Nothing is NULL then.
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  Value validity = validityPointer(table, column);

  EmitSite::Scope scope(context_, "isnull");
  Value absent = builder_.create<LLVM::ICmpOp>(loc_, LLVM::ICmpPredicate::eq, validity,
                                               builder_.create<LLVM::ZeroOp>(loc_, pointer));

  auto ifOp = builder_.create<scf::IfOp>(loc_, TypeRange{builder_.getI1Type()}, absent,
                                         /*withElseRegion=*/true);
  OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(ifOp.thenBlock());
  builder_.create<scf::YieldOp>(loc_, ValueRange{context_.constantFalse()});

  builder_.setInsertionPointToStart(ifOp.elseBlock());
  builder_.create<scf::YieldOp>(loc_, ValueRange{context_.negate(loadBit(validity, row))});
  return ifOp.getResult(0);
}

//===----------------------------------------------------------------------===//
// Encoded fields
//===----------------------------------------------------------------------===//

FieldValue ColumnAccess::loadEncodedField(Value table, int64_t column, int64_t firstBuffer,
                                          codec::SchemeOp scheme, Type fieldType, Value row) {
  Type payload = context_.payloadType(fieldType);
  if (!isa<NullableType>(fieldType)) {
    auto callOp = builder_.create<func::CallOp>(
        loc_, loadEncodedFunc(scheme), ValueRange{table, context_.constantIndex(firstBuffer), row});
    return FieldValue{codec::asPayload(builder_, loc_, callOp.getResult(0), payload), Value()};
  }
  auto callOp = builder_.create<func::CallOp>(
      loc_, loadEncodedNullableFunc(scheme),
      ValueRange{table, context_.constantIndex(column), context_.constantIndex(firstBuffer), row});
  return FieldValue{codec::asPayload(builder_, loc_, callOp.getResult(0), payload),
                    callOp.getResult(1)};
}

// Resulting function signature, for a scheme @quantity of i32:
//   @meld_load_encoded_quantity(%arg0: !llvm.ptr, %arg1: index, %arg2: index) -> i32
func::FuncOp ColumnAccess::loadEncodedFunc(codec::SchemeOp scheme) {
  std::string name = (loadEncodedPrefix + scheme.getSymName()).str();

  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      name, builder_.getFunctionType({pointer, indexType, indexType}, {scheme.getElementType()}),
      [&](Block *entry) {
        Value table = entry->getArgument(0);
        Value firstBuffer = entry->getArgument(1);
        Value row = entry->getArgument(2);

        Value chunkSize = context_.constantIndex(scheme.getChunkSize());
        Value chunk = builder_.create<arith::DivUIOp>(loc_, row, chunkSize);
        Value position = builder_.create<arith::RemUIOp>(loc_, row, chunkSize);
        Value chunkStart =
            context_.asOffset(builder_.create<arith::MulIOp>(loc_, chunk, chunkSize));

        SmallVector<Value> buffers;
        for (size_t buffer = 0, count = codec::channelBuffersOf(scheme).size(); buffer < count;
             ++buffer) {
          Value which = buffer == 0 ? firstBuffer
                                    : builder_.create<arith::AddIOp>(
                                          loc_, firstBuffer, context_.constantIndex(buffer));
          buffers.push_back(loadBufferPointer(table, which));
        }

        Type i32 = builder_.getI32Type();
        codec::ChunkReader reader(scheme, builder_, loc_);
        reader.loadChunk(buffers, builder_.create<arith::IndexCastOp>(loc_, i32, chunk),
                         chunkStart);
        Value value = reader.read(builder_.create<arith::IndexCastOp>(loc_, i32, position));
        builder_.create<func::ReturnOp>(loc_, value);
      });
}

// Resulting function signature, for a scheme @quantity of i32:
//   @meld_load_encoded_nullable_quantity(%arg0: !llvm.ptr, %arg1: index, %arg2: index,
//                                        %arg3: index) -> (i32, i1)
func::FuncOp ColumnAccess::loadEncodedNullableFunc(codec::SchemeOp scheme) {
  std::string name = (loadEncodedPrefix + "nullable_" + scheme.getSymName()).str();

  Type i1 = builder_.getI1Type();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  return context_.emitOrLookupFunc(
      name,
      builder_.getFunctionType({pointer, indexType, indexType, indexType},
                               {scheme.getElementType(), i1}),
      [&](Block *entry) {
        Value table = entry->getArgument(0);
        Value column = entry->getArgument(1);
        Value firstBuffer = entry->getArgument(2);
        Value row = entry->getArgument(3);
        Value loaded = builder_
                           .create<func::CallOp>(loc_, loadEncodedFunc(scheme),
                                                 ValueRange{table, firstBuffer, row})
                           .getResult(0);
        builder_.create<func::ReturnOp>(loc_, ValueRange{loaded, isNullAt(table, column, row)});
      });
}

//===----------------------------------------------------------------------===//
// Strings
//===----------------------------------------------------------------------===//

FieldValue ColumnAccess::loadStringField(Value table, int64_t column, int64_t bytesBuffer,
                                         Type fieldType, Value row) {
  bool nullable = isa<NullableType>(fieldType);
  auto callOp = builder_.create<func::CallOp>(
      loc_, loadStringFunc(nullable),
      ValueRange{table, context_.constantIndex(column), context_.constantIndex(bytesBuffer), row});
  return FieldValue{callOp.getResult(0), nullable ? callOp.getResult(1) : Value()};
}

// Resulting function signature, the flag only for a column admitting NULL:
//   @meld_load_string(%arg0: !llvm.ptr, %arg1: index, %arg2: index, %arg3: index)
//       -> (!llvm.struct<(ptr, i32)>, i1)
func::FuncOp ColumnAccess::loadStringFunc(bool nullable) {
  std::string name = nullable ? "meld_load_string_nullable" : "meld_load_string";

  Type i32 = builder_.getI32Type();
  Type i64 = builder_.getI64Type();
  Type i8 = builder_.getI8Type();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());
  SmallVector<Type> results{context_.stringViewType()};
  if (nullable)
    results.push_back(builder_.getI1Type());
  return context_.emitOrLookupFunc(
      name, builder_.getFunctionType({pointer, indexType, indexType, indexType}, results),
      [&](Block *entry) {
        Value table = entry->getArgument(0);
        Value column = entry->getArgument(1);
        Value bytesBuffer = entry->getArgument(2);
        Value row = entry->getArgument(3);
        Value next = builder_.create<arith::AddIOp>(loc_, row, context_.constantIndex(1));

        // Row `row` runs from its offset to the next one's, which are 64-bit
        // where the buffer after the bytes is there, and 32-bit otherwise.
        Value wide = loadBufferPointer(
            table, builder_.create<arith::AddIOp>(loc_, bytesBuffer, context_.constantIndex(1)));
        Value isWide = builder_.create<LLVM::ICmpOp>(loc_, LLVM::ICmpPredicate::ne, wide,
                                                     builder_.create<LLVM::ZeroOp>(loc_, pointer));
        auto ifOp = builder_.create<scf::IfOp>(loc_, TypeRange{i64, i64}, isWide,
                                               /*withElseRegion=*/true);
        {
          OpBuilder::InsertionGuard guard(builder_);
          auto offsetsAt = [&](Value offsets, Type element, bool extend) {
            SmallVector<Value> bounds;
            for (Value at : {row, next}) {
              Value address = builder_.create<LLVM::GEPOp>(loc_, pointer, element, offsets,
                                                           ValueRange{context_.asOffset(at)});
              Value offset = builder_.create<LLVM::LoadOp>(loc_, element, address);
              bounds.push_back(extend ? builder_.create<arith::ExtSIOp>(loc_, i64, offset)
                                      : offset);
            }
            builder_.create<scf::YieldOp>(loc_, bounds);
          };
          builder_.setInsertionPointToStart(ifOp.thenBlock());
          offsetsAt(wide, i64, false);
          builder_.setInsertionPointToStart(ifOp.elseBlock());
          offsetsAt(valuesPointer(table, column), i32, true);
        }
        Value start = ifOp.getResult(0);
        Value end = ifOp.getResult(1);

        // One string is shorter than 32-bit offsets reach, wherever it starts.
        Value bytes = loadBufferPointer(table, bytesBuffer);
        Value first = builder_.create<LLVM::GEPOp>(loc_, pointer, i8, bytes, ValueRange{start});
        SmallVector<Value> answer{context_.stringView(
            first, builder_.create<arith::TruncIOp>(
                       loc_, i32, builder_.create<arith::SubIOp>(loc_, end, start)))};
        if (nullable)
          answer.push_back(isNullAt(table, column, row));
        builder_.create<func::ReturnOp>(loc_, answer);
      });
}

void ColumnAccess::storeField(Value table, int64_t column, Type fieldType, Value row,
                              FieldValue value) {
  SmallVector<Value> arguments{table, context_.constantIndex(column), row, value.payload};
  // A column that admits NULL takes the flag even from a value that cannot be
  // one, which then says so.
  if (isa<NullableType>(fieldType))
    arguments.push_back(value.nullable() ? value.isNull : context_.constantFalse());
  builder_.create<func::CallOp>(loc_, storeFieldFunc(fieldType), arguments);
}

// Resulting function signature, the last argument there only for a field that
// admits NULL:
//   @meld_store_field_i64(%arg0: !llvm.ptr, %arg1: index, %arg2: index, %arg3: i64, %arg4: i1)
func::FuncOp ColumnAccess::storeFieldFunc(Type fieldType) {
  Type payload = context_.payloadType(fieldType);
  bool nullable = isa<NullableType>(fieldType);

  std::string name = storeFieldPrefix.str();
  if (nullable)
    name += "nullable_";
  if (isa<LLVM::LLVMStructType>(payload))
    name += "view";
  else
    llvm::raw_string_ostream(name) << payload;

  Type i1 = builder_.getI1Type();
  Type indexType = builder_.getIndexType();
  Type pointer = LLVM::LLVMPointerType::get(builder_.getContext());

  SmallVector<Type> arguments{pointer, indexType, indexType, payload};
  if (nullable)
    arguments.push_back(i1);

  return context_.emitOrLookupFunc(
      name, builder_.getFunctionType(arguments, {}), [&](Block *entry) {
        Value table = entry->getArgument(0);
        Value column = entry->getArgument(1);
        Value row = entry->getArgument(2);
        Value stored = entry->getArgument(3);
        Value values = valuesPointer(table, column);

        if (EmitContext::isBitPacked(payload)) {
          storeBit(values, row, stored);
        } else {
          Value element = builder_.create<LLVM::GEPOp>(loc_, pointer, payload, values,
                                                       ValueRange{context_.asOffset(row)});
          builder_.create<LLVM::StoreOp>(loc_, stored, element);
        }

        // The validity bitmap arrives zeroed, which reads as every row NULL, so
        // a row that is not says so with its bit.
        if (nullable)
          storeBit(validityPointer(table, column), row, context_.negate(entry->getArgument(4)));

        builder_.create<func::ReturnOp>(loc_);
      });
}
