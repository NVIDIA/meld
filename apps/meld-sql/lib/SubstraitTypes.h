//===- SubstraitTypes.h - Substrait's types and literals --------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The leaves of a Substrait plan: what a type is, and what a literal is.
// Both are read out of protobuf's JSON encoding, where a field at its
// default value is not written at all — a struct field reference to field
// zero is the empty object, and so is a count of zero. Every reader here
// supplies the default rather than insisting on the key.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_SQL_SUBSTRAITTYPES_H
#define MELD_SQL_SUBSTRAITTYPES_H

#include "meldsql/Error.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Types.h"

#include "llvm/Support/JSON.h"

#include <optional>

namespace meldsql {

/// Substrait's `i64` arrives as a JSON string, because that is how protobuf
/// writes a 64-bit integer, and its narrower integers arrive as numbers.
/// Reads either.
std::optional<int64_t> readInteger(const llvm::json::Value &value);

/// The field a struct reference names. Protobuf omits a zero, so an empty
/// object is field zero and not a malformed reference.
std::optional<unsigned> readFieldIndex(const llvm::json::Object &structField);

/// The dialect type of the Substrait type `type`, nullability included: a
/// nullable Substrait type becomes `!meld.nullable<T>`.
///
/// Substrait's `binary` and `decimal` have no counterpart in the dialect,
/// and are reported rather than approximated. Its `string` becomes
/// `!meld.dict_string` when `codeDomain` names a domain — the planner was
/// told a column of codes is `VARCHAR`, because the strings are what a
/// query means by it — and otherwise `!meld.string`, which only a constant
/// can be.
llvm::Expected<mlir::Type> importType(const llvm::json::Object &type, mlir::Builder &builder,
                                      llvm::StringRef codeDomain = {});

/// The same type with its nullability stripped, which is what a literal of
/// it is: a literal that is not NULL means the same at either nullability,
/// and the dialect admits only one of the two spellings.
mlir::Type valueTypeOf(mlir::Type type);

/// The type a NULL of `type` has, which is the nullable one whatever the
/// plan said of the literal's own nullability.
///
/// There is none for `!meld.string`: the only string Meld has is a constant
/// standing beside a column of codes, and a constant is text and not the
/// absence of it.
llvm::Expected<mlir::Type> nullTypeOf(mlir::Type type);

/// The attribute holding the Substrait literal `literal`, at the dialect
/// type the literal states for itself.
///
/// Nothing is returned for the `null` arm, which is `meld.null` and not a
/// value, and for the literal types the dialect cannot hold.
llvm::Expected<mlir::TypedAttr> importLiteral(const llvm::json::Object &literal,
                                              mlir::Builder &builder);

/// The attribute holding `literal` converted to `target`, or a null
/// attribute when the conversion is not one that can be done here and the
/// caller should emit a cast instead.
///
/// This is what makes a cast of a literal a literal again. A planner writes
/// `l_discount BETWEEN 0.05 AND 0.07` as decimals cast to the column's
/// `fp64`, and `l_quantity < 24` as an `i32` cast to the same. Converting
/// them while importing is both what the dialect wants — it has no decimal
/// type to cast from — and what keeps the plan readable.
llvm::Expected<mlir::TypedAttr> importLiteralAs(const llvm::json::Object &literal,
                                                mlir::Type target, mlir::Builder &builder);

/// Whether `literal` is the `null` arm, which is an operation of its own.
bool isNullLiteral(const llvm::json::Object &literal);

} // namespace meldsql

#endif // MELD_SQL_SUBSTRAITTYPES_H
