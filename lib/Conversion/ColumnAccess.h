//===- ColumnAccess.h - Reading and writing Arrow columns -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Where a row of a column sits and how it is read and written: the
// arithmetic on the buffer pointers a unit is handed, and the validity bit
// that says whether what was read means anything. One function serves every
// column of a type, so what is generated follows the types a plan touches
// rather than its columns. An encoded column is read through its scheme.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_LIB_CONVERSION_COLUMNACCESS_H
#define MELD_LIB_CONVERSION_COLUMNACCESS_H

#include "EmitContext.h"

#include "meld/Dialect/Codec/IR/CodecOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"

namespace mlir::meld {

/// Reads and writes the columns of a table in the layout the unit ABI hands
/// them over in: a flat array of buffer pointers, a column at a time.
class ColumnAccess {
public:
  explicit ColumnAccess(EmitContext &context)
      : context_(context), builder_(context.builder()), loc_(context.loc()) {}

  /// The `which`th pointer of a flat array of buffer pointers.
  Value loadBufferPointer(Value table, Value which);

  Value validityPointer(Value table, Value column);

  /// Where the value of row `row` of a column of `payload` sits. Not for
  /// a boolean, which is a bit of a bitmap and has no address of its own.
  Value payloadPointer(Value table, Value column, Type payload, Value row);

  /// Writes `value` into bit `index` of `bitmap`.
  void storeBit(Value bitmap, Value index, Value value);

  /// The value of a field, without asking whether it is NULL. A running
  /// total read back out of the table wants this: whether the group has
  /// seen a value decides what the answer is, not what to fold into.
  Value loadPayload(Value table, Value column, Type payload, Value row);

  /// Reads column `column` of `table` at `row`. One function serves every
  /// column of a type, so the name carries the type rather than the column.
  /// A column admitting no NULL is read by the payload loader itself, that
  /// being all there is to reading one.
  FieldValue loadField(Value table, int64_t column, Type fieldType, Value row);

  /// Reads column `column`, encoded with `scheme`, whose channels' buffers
  /// start at pointer `firstBuffer` of `table`. A value is read at the
  /// scheme's type and then made the field's (`codec::asPayload`), so one
  /// loader serves every column of a scheme.
  FieldValue loadEncodedField(Value table, int64_t column, int64_t firstBuffer,
                              codec::SchemeOp scheme, Type fieldType, Value row);

  /// Reads string column `column`, whose bytes are pointer `bytesBuffer` of
  /// `table`, as a view of those bytes.
  FieldValue loadStringField(Value table, int64_t column, int64_t bytesBuffer, Type fieldType,
                             Value row);

  /// Writes `value` into column `column` of `table` at `row`, named after the
  /// type the same way the loader is.
  void storeField(Value table, int64_t column, Type fieldType, Value row, FieldValue value);

private:
  /// Loads bit `index` of the bitmap at `bitmap`, in Arrow's order: byte
  /// `index / 8`, and within it the bit `index % 8` counting from the least
  /// significant end.
  Value loadBit(Value bitmap, Value index);
  func::FuncOp loadBitFunc();
  func::FuncOp storeBitFunc();

  Value valuesPointer(Value table, Value column);

  /// Where column `column`'s `which` pointer sits in that array.
  Value bufferSlot(Value column, int64_t which);

  /// Whether row `row` of a column is NULL.
  Value isNullAt(Value table, Value column, Value row);

  func::FuncOp loadPayloadFunc(Type payload);
  func::FuncOp loadFieldFunc(Type fieldType);
  func::FuncOp loadEncodedFunc(codec::SchemeOp scheme);
  func::FuncOp loadEncodedNullableFunc(codec::SchemeOp scheme);
  func::FuncOp loadStringFunc(bool nullable);
  func::FuncOp storeFieldFunc(Type fieldType);

  EmitContext &context_;
  OpBuilder &builder_;
  Location &loc_;
};

} // namespace mlir::meld

#endif // MELD_LIB_CONVERSION_COLUMNACCESS_H
