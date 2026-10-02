//===- SubstraitImporter.h - Substrait into the meld dialect ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The meld dialect is a Substrait plan written as MLIR, so most of this is
// transcription: a `ReadRel` over a `NamedTable` becomes a
// `meld.named_table`, a `FilterRel` becomes a `meld.filter`, and a function
// keeps the key the plan resolved it to.
//
// What is not transcription is the handful of places the dialect decided
// something Substrait leaves open, and the import is where those decisions
// are made rather than deferred:
//
//   * Substrait numbers its extensions and refers to them by anchor; the
//     dialect uses symbols, so the anchors are resolved here.
//   * Substrait lets a relation re-order and drop its own output with an
//     `emit` mapping; the dialect has no such thing, because a project
//     says where a value goes. The mapping is carried along and folded
//     into the next project, or realised as one at the root.
//   * Substrait's `IfThen` may leave its `else` out and may give its arms
//     types that only agree after a conversion; the dialect wants every
//     arm written and every arm at the result's type.
//   * Substrait writes a literal at whatever type the planner gave it and
//     casts it into place. A decimal is such a type, and the dialect has
//     no decimal, so a literal under a cast is converted rather than cast.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_SQL_SUBSTRAITIMPORTER_H
#define MELD_SQL_SUBSTRAITIMPORTER_H

#include "meldsql/Catalog.h"
#include "meldsql/Error.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include "llvm/ADT/StringRef.h"

namespace meldsql {

/// Imports the Substrait plan in `json`, which is the JSON encoding of the
/// protobuf, as a module holding one `meld.plan`.
///
/// `catalog` resolves the tables the plan reads: a plan names a table by
/// however many parts the producer kept, and Meld has to be handed the
/// name its binding used.
llvm::Expected<mlir::OwningOpRef<mlir::ModuleOp>>
importSubstrait(llvm::StringRef json, const Catalog &catalog, mlir::MLIRContext &context);

} // namespace meldsql

#endif // MELD_SQL_SUBSTRAITIMPORTER_H
