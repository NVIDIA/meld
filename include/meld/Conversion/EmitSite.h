//===- EmitSite.h - What a unit lends the code written into it --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The vocabulary a piece of a unit written outside the core is given: a
// value as the generated code carries one, and where code is being
// written.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CONVERSION_EMITSITE_H
#define MELD_CONVERSION_EMITSITE_H

#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"

namespace mlir::meld {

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

/// Where code is written, and the constants it stands on. The whole of
/// what the unit being built lends a piece of itself it did not write.
class EmitSite {
public:
  virtual ~EmitSite() = default;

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

} // namespace mlir::meld

#endif // MELD_CONVERSION_EMITSITE_H
