//===- MeldTypes.h - Types in the meld dialect ------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDTYPES_H
#define MELD_DIALECT_MELD_IR_MELDTYPES_H

#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Dialect/Meld/IR/MeldEnums.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"

#include <optional>

#define GET_TYPEDEF_CLASSES
#include "meld/Dialect/Meld/IR/MeldTypes.h.inc"

namespace mlir::meld {

/// Whether `type` is one of the scalar types the dialect admits, before
/// nullability: `i1`, `i8`, `i16`, `i32`, `i64`, `f32`, `f64`, `!meld.date`,
/// `!meld.timestamp` or `!meld.dict_string`.
bool isScalarType(Type type);

/// Whether `type` can be a field of a relation, and so the type of an
/// expression over one: a scalar type, or a nullable one.
bool isFieldType(Type type);

/// `type` without its nullability, which is `type` itself where it had
/// none. What a field is a field of, once admitting NULL is set aside.
Type valueTypeOf(Type type);

/// The type an average of values of type `fieldType` adds them up in,
/// which is wider than the average answers in, or nothing where averaging
/// such values is not defined.
///
/// An average answers in the type of what it averaged, and the sum on the
/// way there does not fit in it: eight i32s near the top of the type add
/// up past it, though their average is an i32 like any of them. So the
/// sum is kept in the widest of its kind and narrowed once, as the
/// quotient is taken, which is where it is an average again and in range
/// again. Substrait says the same in its own words, giving every integral
/// average an intermediate of `i64` and `avg:fp32` one of `fp64`.
///
/// Nullability carries over, because the sum of no values is still NULL.
/// A boolean, a date and a timestamp have no average: they are a truth
/// and two points in time rather than quantities to add up, and Substrait
/// declares an average of none of them.
std::optional<Type> averageSumType(Type fieldType);

} // namespace mlir::meld

#endif // MELD_DIALECT_MELD_IR_MELDTYPES_H
