//===- AnswerDecode.h - The strings a root's codes stood for ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// A code is how a string is stored and how it travels through a unit, not
// what it means. So a root answering with a dictionary-encoded column
// answers with the strings: the codes stop at the edge, where the answer
// leaves Meld.
//
// It happens here rather than in the unit because a unit streams one row at
// a time and writes a fixed-width column; a string column is laid out from
// values whose lengths are known only once they are all in. By then the rows
// are the ones the root answers with, and there are as few of them as there
// are going to be — a group's key is decoded once however many rows folded
// into it.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_ANSWERDECODE_H
#define MELD_EXECUTION_ANSWERDECODE_H

#include "meld/Dialect/Meld/IR/MeldTypes.h"
#include "meld/Execution/Dictionary.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <memory>
#include <string>

namespace mlir::meld {

/// A column of an answer that holds codes, and the dictionary saying what
/// they stand for. The dictionary is the caller's, which outlives the run.
struct DecodedColumn {
  unsigned column;
  const Dictionary *dictionary;
};

/// Which of the columns a root answering with `answerType` hold codes,
/// each against the dictionary `dictionaries` binds its domain to. Read
/// off the plan before it is compiled, because compiling replaces a plan
/// with the code that runs it.
///
/// Every domain the root answers with has to be bound. A plan and the
/// dictionaries it is run against come from one store, so a domain with
/// none is that store disagreeing with itself, and the process ends.
SmallVector<DecodedColumn> decodedColumnsOf(RelationType answerType,
                                            const DictionaryMap &dictionaries);

/// `table` with each of `columns` replaced by the strings its codes stand
/// for.
arrow::Result<std::shared_ptr<arrow::Table>> decodeAnswer(const arrow::Table &table,
                                                          ArrayRef<DecodedColumn> columns);

} // namespace mlir::meld

#endif // MELD_EXECUTION_ANSWERDECODE_H
