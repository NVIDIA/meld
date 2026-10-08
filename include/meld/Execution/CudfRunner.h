//===- CudfRunner.h - Running a plan through cuDF ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// A backend that compiles nothing. Where the CPU and GPU targets turn a
// plan into code, this turns it into cuDF library calls and lets cuDF's
// own kernels do the work: a filter becomes a mask and a gather, a
// projection an expression evaluated over a column, an aggregate a
// reduction.
//
// It is here to be compared against. The same plans, the same inputs and
// the same answers, by a route that shares nothing with Meld's own code
// generation, which is what makes a disagreement between them mean
// something.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_CUDFRUNNER_H
#define MELD_EXECUTION_CUDFRUNNER_H

#include "meld/Config.h"

#if MELD_ENABLE_CUDF

#include "meld/Execution/Dictionary.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringMap.h"

#include <arrow/type_fwd.h>

#include <memory>
#include <vector>

namespace mlir::meld {

/// Runs the plans in `module` over `tables` through cuDF, returning one
/// table per root.
///
/// Unlike the compiling backends this does not consume the module, and it
/// takes each input table whole rather than in fragments: cuDF is given
/// columns and finds its own parallelism within them, so splitting them up
/// first would only get in its way.
///
/// `dictionaries` answers for the domains the roots answer with, the same
/// ones and for the same reason as on the other targets: cuDF groups and
/// compares the codes, and the strings they stand for are what comes back.
FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
runPlanWithCudf(ModuleOp module, const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables,
                const DictionaryMap &dictionaries);

} // namespace mlir::meld

#endif // MELD_ENABLE_CUDF

#endif // MELD_EXECUTION_CUDFRUNNER_H
