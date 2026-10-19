//===- AggregateFold.h - What an aggregate does to a value ------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Everything about a measure that turns on which aggregate it is, in one
// object per aggregate: what its running value starts at, what a row folds
// into it, and the atomic that fold is where the value is shared.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CONVERSION_AGGREGATEFOLD_H
#define MELD_CONVERSION_AGGREGATEFOLD_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"

#include <optional>

namespace mlir::meld {

class FoldContext {
public:
  virtual ~FoldContext() = default;

  virtual OpBuilder &builder() = 0;

  /// The location code is being written under. Mutable because it moves:
  /// a helper shared by every row is built under its own.
  virtual Location &loc() = 0;

  /// A constant standing for `value`, made once per function and cached.
  virtual Value constantOf(TypedAttr value) = 0;

  virtual Value zeroOf(Type type) = 0;

  /// The value one of an integer `type`: the row a count adds.
  virtual Value oneOf(Type type) = 0;
};

/// How one aggregate keeps a running value. Stateless, and shared by every
/// measure that folds this way.
class AggregateFold {
public:
  virtual ~AggregateFold() = default;

  /// The bare Substrait name it answers to, which also names the folds
  /// emitted for it.
  virtual StringRef name() const = 0;

  /// Whether it folds a value of the row rather than counting rows.
  virtual bool foldsValue() const { return true; }

  /// Whether the running value carries a flag saying a row has reached it,
  /// which is what tells a running value of no rows from one of rows.
  virtual bool tracksSeen() const { return true; }

  /// What a running value starts at, folding into which leaves it alone.
  virtual Value identity(FoldContext &context, Type payload) const = 0;

  /// The running value after a row that counts. `value` is null where
  /// `foldsValue()` is false, and `seen` says whether any row has reached
  /// it yet.
  virtual Value emitFold(FoldContext &context, Value running, Value value, Value seen) const = 0;

  /// The atomic the fold is where lanes share the running value, or
  /// nothing where it is not a single atomic.
  virtual std::optional<LLVM::AtomicBinOp> atomicFold(Type payload) const = 0;
};

void registerAggregateFold(const AggregateFold *fold);

/// The fold the bare Substrait function name `name` asks for, or null
/// where no aggregate answers to it.
const AggregateFold *aggregateFoldFor(StringRef name);

} // namespace mlir::meld

#endif // MELD_CONVERSION_AGGREGATEFOLD_H
