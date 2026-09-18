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

#define GET_TYPEDEF_CLASSES
#include "meld/Dialect/Meld/IR/MeldTypes.h.inc"

namespace mlir::meld {

/// Whether `type` is one of the scalar types the dialect admits, before
/// nullability: `i1`, `i8`, `i16`, `i32`, `i64`, `f32`, `f64`, `!meld.date` or
/// `!meld.timestamp`.
bool isScalarType(Type type);

/// Whether `type` can be a field of a relation, and so the type of an
/// expression over one: a scalar type, or a nullable one.
bool isFieldType(Type type);

} // namespace mlir::meld

#endif // MELD_DIALECT_MELD_IR_MELDTYPES_H
