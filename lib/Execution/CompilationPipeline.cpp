//===- CompilationPipeline.cpp - Lowering a plan to LLVM -------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/CompilationPipeline.h"

#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;
using namespace mlir::meld;

void mlir::meld::buildCompilationPipeline(OpPassManager &passManager, UnitTarget target,
                                          const DictionaryMap *dictionaries,
                                          GroupTableChooser chooseGroupTable, UnitLanes lanes,
                                          GroupFolds groupFolds) {
  // Meld's own lowering leaves a mixture of arith, scf and llvm, which the
  // standard conversions finish. Nothing after the first pass is specific to
  // Meld, which is the point: the units are ordinary code by the time LLVM
  // sees them, and the target only decides what that first pass builds.
  passManager.addPass(createConvertMeldToExecutionUnitPass(
      target, dictionaries, std::move(chooseGroupTable), lanes, groupFolds));
  passManager.addPass(createInlinerPass());
  passManager.addPass(createCanonicalizerPass());
  passManager.addPass(createCSEPass());
  passManager.addPass(createSCFToControlFlowPass());
  passManager.addPass(createConvertIndexToLLVMPass());
  passManager.addPass(createArithToLLVMConversionPass());
  passManager.addPass(createConvertControlFlowToLLVMPass());
  passManager.addPass(createConvertFuncToLLVMPass());
  passManager.addPass(createReconcileUnrealizedCastsPass());
}

std::string mlir::meld::executionUnitText(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);

  // Fresh out of the pass manager, so the printer has nothing to check.
  OpPrintingFlags flags;
  flags.assumeVerified();
  for (auto funcOp : module.getOps<LLVM::LLVMFuncOp>()) {
    if (!funcOp.getName().starts_with(executionUnitPrefix))
      continue;
    funcOp->print(stream, flags);
  }
  return text;
}
