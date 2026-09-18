//===- ArrowTable.h - Relations as Arrow tables -----------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The dialect's relation types and Arrow's schemas describe the same thing,
// and this is where the two meet: a plan states the type of every table it
// reads, so a file only has to supply the values.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_ARROWTABLE_H
#define MELD_EXECUTION_ARROWTABLE_H

#include "meld/Dialect/Meld/IR/MeldTypes.h"

#include "mlir/IR/Types.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <memory>

namespace mlir::meld {

/// The Arrow type a field of a relation is stored as. Nullability is part of
/// the dialect's type but part of the *field* in Arrow, so it is reported
/// separately rather than being folded into the type.
arrow::Result<std::shared_ptr<arrow::DataType>> toArrowType(Type fieldType);

/// The Arrow schema of `relationType`, with `names` naming its fields.
arrow::Result<std::shared_ptr<arrow::Schema>> toArrowSchema(RelationType relationType,
                                                            ArrayRef<StringRef> names);

/// Reads a table from `path`, which is Arrow IPC when it ends in `.arrow` and
/// CSV otherwise. The file supplies values, not types: `schema` says what to
/// read them as, so a CSV column reads as the plan says it should and an IPC
/// file is checked against what the plan expected.
arrow::Result<std::shared_ptr<arrow::Table>>
readTable(StringRef path, const std::shared_ptr<arrow::Schema> &schema);

/// Writes `table` to `path` as Arrow IPC.
arrow::Status writeTable(StringRef path, const arrow::Table &table);

} // namespace mlir::meld

#endif // MELD_EXECUTION_ARROWTABLE_H
