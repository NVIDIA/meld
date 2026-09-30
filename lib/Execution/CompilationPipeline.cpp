//===- CompilationPipeline.cpp - Lowering a plan to LLVM -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/CompilationPipeline.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;
using namespace mlir::meld;

void mlir::meld::buildCompilationPipeline(OpPassManager &passManager, UnitTarget target) {
  // Meld's own lowering leaves a mixture of arith, scf and llvm, which the
  // standard conversions finish. Nothing after the first pass is specific to
  // Meld, which is the point: the units are ordinary code by the time LLVM
  // sees them, and the target only decides what that first pass builds.
  passManager.addPass(createConvertMeldToExecutionUnitPass(target));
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
