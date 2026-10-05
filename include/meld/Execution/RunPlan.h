//===- RunPlan.h - Running a plan over Arrow tables -------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_RUNPLAN_H
#define MELD_EXECUTION_RUNPLAN_H

#include "meld/Execution/Target.h"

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

/// How a plan is to be run.
struct RunOptions {
  /// Where the execution units run.
  Target target = Target::Cpu;

  /// How many calls of a unit a table is run in on the CPU, each over a
  /// share of the table's fragments. The calls are independent, so this is
  /// where the parallelism is there; on a GPU the threads within one
  /// launch are, and every fragment a card is given goes over in one call.
  unsigned threads = 1;

  /// The most rows a fragment may have, splitting the ones the table
  /// arrived with. Zero takes them as they are.
  ///
  /// It no longer says how many calls of a unit there are: the fragments a
  /// call is to read go over to it together, so cutting a table finer is
  /// only about how its rows are reached.
  int64_t chunkRows = 0;

  /// The launch shape for the GPU target. Zero picks one from the number of
  /// rows there are to get through.
  unsigned blockSize = 0;
  unsigned gridSize = 0;
};

/// Compiles the plans in `module` and runs them over `tables`, which are
/// bound by the names `inputs` reported. One table comes back per root, in
/// the order the roots appear. `module` is consumed.
///
/// `inputs` is what `planInputs` read off this same module, which the caller
/// has already needed in order to produce `tables` at all.
///
/// An input table is read in fragments, and the fragments are dealt out
/// among the calls of the compiled unit that are to read them: a share
/// apiece to the CPU threads, or everything a card is to read in the one
/// launch. The calls are independent, which is where the parallelism is.
/// What runs them, and how many at once, `options` says.
FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
runPlan(ModuleOp module, const PlanInputs &inputs,
        const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables, const RunOptions &options);

} // namespace mlir::meld

#endif // MELD_EXECUTION_RUNPLAN_H
