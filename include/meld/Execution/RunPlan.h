//===- RunPlan.h - Running a plan over Arrow tables -------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_RUNPLAN_H
#define MELD_EXECUTION_RUNPLAN_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringMap.h"

#include <arrow/type_fwd.h>

#include <memory>
#include <string>
#include <vector>

namespace mlir::meld {

/// What one root reads, and what it needs to be told to read it.
struct RootInput {
  /// The table the root names.
  std::string tableName;

  /// The schema it is read with. A plan states the type of every column it
  /// reads, so this is known before any data is.
  std::shared_ptr<arrow::Schema> schema;
};

/// One entry per root, in the order the roots read. Two roots may name the
/// same table, and each still says how it reads it.
using PlanInputs = std::vector<RootInput>;

/// What each root of the plans in `module` reads. Read before compiling,
/// because compiling replaces the plans with the code that runs them.
FailureOr<PlanInputs> planInputs(ModuleOp module);

/// Compiles the plans in `module` and runs them over `tables`, which are
/// bound by the names `inputs` reported. One table comes back per root, in
/// the order the roots appear. `module` is consumed.
///
/// `inputs` is what `planInputs` read off this same module, which the caller
/// has already needed in order to produce `tables` at all.
///
/// Each of an input table's chunks is one call of the compiled unit, which
/// is where the parallelism is: the chunks of a table are independent, and
/// `threads` of them run at once. `chunkRows` caps how many rows a chunk
/// has, splitting the ones the table arrived with; zero takes them as they
/// are.
FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
runPlan(ModuleOp module, const PlanInputs &inputs,
        const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables, unsigned threads,
        int64_t chunkRows = 0);

} // namespace mlir::meld

#endif // MELD_EXECUTION_RUNPLAN_H
