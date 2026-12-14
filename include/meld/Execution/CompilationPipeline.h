//===- CompilationPipeline.h - Lowering a plan to LLVM ---------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What both compilers run before they part ways. A plan becomes the same
// LLVM dialect module whether ORC or the NVPTX backend is to take it, so
// the passes that get it there are described once.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_COMPILATIONPIPELINE_H
#define MELD_EXECUTION_COMPILATIONPIPELINE_H

#include "meld/Conversion/MeldToExecutionUnit.h"

#include "mlir/IR/BuiltinOps.h"

#include <string>

namespace mlir {
class OpPassManager;

namespace meld {

/// Adds to `passManager` the passes that turn the plans in a module into
/// execution units in the LLVM dialect, ready to be translated to LLVM IR.
/// `dictionaries` is what the plans' domains are resolved against, and has
/// to outlive the run. `lanes` is passed to the execution-unit pass.
void buildCompilationPipeline(OpPassManager &passManager, UnitTarget target,
                              const DictionaryMap *dictionaries = nullptr,
                              GroupTableChooser chooseGroupTable = {},
                              UnitLanes lanes = UnitLanes::Grid,
                              GroupFolds groupFolds = GroupFolds::Warp);

/// The execution units of `module` as text, which is everything the code
/// compiled from them is decided by once the pipeline above has had them.
/// A unit carries all it does by that point, bar the runtime functions it
/// calls, and those are the same for all plans.
/// It leaves out the values the plan was written with, which sit on the
/// module rather than in a unit, so two plans alike but for those are one
/// text here. See `LiteralBuffer.h`.
std::string executionUnitText(ModuleOp module);

} // namespace meld
} // namespace mlir

#endif // MELD_EXECUTION_COMPILATIONPIPELINE_H
