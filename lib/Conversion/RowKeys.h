//===- RowKeys.h - A row's keys as the runtime is handed them ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_LIB_CONVERSION_ROWKEYS_H
#define MELD_LIB_CONVERSION_ROWKEYS_H

#include "EmitContext.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"

namespace mlir::meld {

/// Writes a row's keys where the runtime reads them.
class RowKeys {
public:
  explicit RowKeys(EmitContext &context)
      : context_(context), builder_(context.builder()), loc_(context.loc()) {}

  /// Room for `words` words in the unit's own frame, which is where
  /// everything handed to the runtime a row at a time goes. One array
  /// serves every row — it is written and read within the call below it —
  /// so this belongs above the loops and not in them.
  Value buffer(size_t words);

  /// A key spelled the one way a table is to see it, so that two keys
  /// standing for one value are the same bits.
  ///
  /// Only a float needs it, and only a table built in a unit can have
  /// one: a join's build side is bucketed on the host from the bytes a
  /// column holds, so a float key keeps it out of a table rather than
  /// being canonicalised into one.
  FieldValue canonical(FieldValue key);

  /// Writes `values` into `buffer`, a word each and a string's view as its
  /// pointer and length, and answers with the
  /// mask of which of them are NULL. One function serves every row of a
  /// shape, so the name carries the types packed and which of them admit
  /// NULL, that being all the packing depends on.
  Value pack(Value buffer, ArrayRef<FieldValue> values);

private:
  /// A payload as the single word the runtime is handed it in.
  Value valueBits(Value payload);

  func::FuncOp packFunc(ArrayRef<FieldValue> values);

  EmitContext &context_;
  OpBuilder &builder_;
  Location &loc_;
};

} // namespace mlir::meld

#endif // MELD_LIB_CONVERSION_ROWKEYS_H
