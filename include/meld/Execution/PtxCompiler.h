//===- PtxCompiler.h - Compiling a plan for a GPU ---------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The other end of the same compiler. A plan lowers to the same loop for
// both machines, and only the last step differs: where the CPU hands the
// LLVM module to ORC, this hands it to the NVPTX backend and gets back the
// text a driver will assemble.
//
// This needs no GPU, only LLVM's NVPTX target, so a machine with none can
// still compile a plan for one and be tested on what comes out.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_PTXCOMPILER_H
#define MELD_EXECUTION_PTXCOMPILER_H

#include "meld/Config.h"
#include "meld/Conversion/MeldToExecutionUnit.h"
#include "meld/Execution/Dictionary.h"

#if MELD_ENABLE_NVPTX

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <string>

namespace mlir::meld {

/// Registers what compiling a plan for a GPU needs to parse and translate.
void registerPtxDialects(DialectRegistry &registry);

/// Compiles the plans in `module` into PTX for `architecture`, which names
/// a compute capability the way the toolchain does, as in `sm_80`.
/// `module` is consumed, and `dictionaries` is what the plans' domains are
/// resolved against.
///
/// The PTX is kept and handed out again to anything that asks for the same
/// units at the same architecture and level, so two plans that lower to the
/// same units go through the backend once in a process.
///
/// With `UnitLanes::Grid` each unit is a kernel that Meld can launch. With
/// `UnitLanes::External` each unit is a function instead, for a caller that
/// links the unit into a kernel of its own and calls it from there.
FailureOr<std::string> compileToPtx(ModuleOp module, StringRef architecture,
                                    const DictionaryMap *dictionaries = nullptr,
                                    unsigned optimise = 3, GroupTableChooser chooseGroupTable = {},
                                    UnitLanes lanes = UnitLanes::Grid,
                                    GroupFolds groupFolds = GroupFolds::Warp);

/// The architecture to compile for when nothing says otherwise. Every GPU
/// Meld is likely to meet can load PTX built for this and assemble it for
/// itself, so it is a floor rather than a guess.
inline constexpr const char *defaultArchitecture = "sm_70";

} // namespace mlir::meld

#endif // MELD_ENABLE_NVPTX

#endif // MELD_EXECUTION_PTXCOMPILER_H
