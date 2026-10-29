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
#include <optional>

namespace mlir::meld {

/// The key a store records a code column's domain under, in the metadata of
/// the Arrow field holding it.
inline constexpr llvm::StringLiteral dictionaryDomainKey = "meld.dictionary";

/// The Arrow type a field of a relation is stored as. Nullability is part of
/// the dialect's type but part of the *field* in Arrow, so it is reported
/// separately rather than being folded into the type.
arrow::Result<std::shared_ptr<arrow::DataType>> toArrowType(Type fieldType);

/// The Arrow schema of `relationType`, with `names` naming its fields.
arrow::Result<std::shared_ptr<arrow::Schema>> toArrowSchema(RelationType relationType,
                                                            ArrayRef<StringRef> names);

/// Picks the columns `schema` names out of `table`, in the order it names
/// them, and returns them under that schema. No value moves: the columns
/// are the ones that were there.
///
/// A scan names the columns it reads, which is Substrait's projection into
/// the scan, so a table is free to hold more columns and to hold them in
/// another order — and it has to be, because one table is bound per name
/// however many roots read it and however differently. Types have to
/// agree. Nullability is checked against the values rather than against
/// the table's own schema, because a CSV reader marks every column
/// nullable whatever the file holds: where the plan promises a column has
/// no NULLs, the promise is what is tested. An encoded column agrees by the
/// type it decodes to, and is selected encoded.
std::shared_ptr<arrow::Table> selectColumns(const arrow::Table &table,
                                            const std::shared_ptr<arrow::Schema> &schema,
                                            const Twine &source);

/// Reads a table from `path`, which is Arrow IPC when it ends in `.arrow` and
/// CSV otherwise. The file supplies values, not types: `schema` says what to
/// read them as, so a CSV column reads as the plan says it should and an IPC
/// file is checked against what the plan expected.
arrow::Result<std::shared_ptr<arrow::Table>>
readTable(StringRef path, const std::shared_ptr<arrow::Schema> &schema);

/// Writes `table` to `path` as Arrow IPC.
arrow::Status writeTable(StringRef path, const arrow::Table &table);

/// How many bytes one value of `type` takes, or nothing when Meld's
/// runtime has no reading of the type. A boolean is a bit and takes none
/// of its own. A date is the day count it is stored as and a timestamp the
/// tick count, which is how the generated code reads them too.
///
/// This is a width and not a type because it is what a group table is
/// told: all it does with a value is move it from one slot to another.
std::optional<int32_t> valueBytesOf(const arrow::DataType &type);

/// Room for `rows` rows of `field`: its values, and a validity bitmap
/// when the field admits NULL. Bitmaps are zeroed because everything that
/// fills a column here only ever sets bits in one, and a validity bitmap
/// of zeroes reads as every row NULL, which is what an unwritten row is.
arrow::Result<std::shared_ptr<arrow::ArrayData>> allocateColumn(const arrow::Field &field,
                                                                int64_t rows);

} // namespace mlir::meld

#endif // MELD_EXECUTION_ARROWTABLE_H
