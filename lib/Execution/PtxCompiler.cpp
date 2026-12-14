//===- PtxCompiler.cpp - Compiling a plan for a GPU ------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/PtxCompiler.h"

#if MELD_ENABLE_NVPTX

#include "meld/Conversion/MeldToExecutionUnit.h"
#include "meld/Dialect/Codec/IR/CodecDialect.h"
#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Execution/CompilationPipeline.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Target/Nvptx.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/Support/ManagedStatic.h"

#include <mutex>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// The PTX compiled so far, by the units it was compiled from and the
/// machine it was compiled for.
struct PtxCache {
  std::mutex mutex;
  llvm::StringMap<std::string> byUnits;
};

llvm::ManagedStatic<PtxCache> compiledPtx;

} // namespace

void mlir::meld::registerPtxDialects(DialectRegistry &registry) {
  registry.insert<MeldDialect, codec::CodecDialect, arith::ArithDialect, cf::ControlFlowDialect,
                  func::FuncDialect, scf::SCFDialect, LLVM::LLVMDialect, NVVM::NVVMDialect>();

  // See the comments in the CPU version.
  func::registerInlinerExtension(registry);
  LLVM::registerInlinerInterface(registry);
  NVVM::registerInlinerInterface(registry);

  registerNvptxTranslations(registry);
}

FailureOr<std::string> mlir::meld::compileToPtx(ModuleOp module, StringRef architecture,
                                                const DictionaryMap *dictionaries,
                                                unsigned optimise,
                                                GroupTableChooser chooseGroupTable, UnitLanes lanes,
                                                GroupFolds groupFolds) {
  // The same conversions as the CPU runs, over a body that differs only in
  // where a lane's rows come from. The NVVM operations the lowering leaves
  // pass through them untouched, to be translated further down.
  PassManager passManager(module.getContext());
  buildCompilationPipeline(passManager, UnitTarget::Gpu, dictionaries, std::move(chooseGroupTable),
                           lanes, groupFolds);
  if (failed(passManager.run(module)))
    return failure();

  // Lowering a plan is cheap beside compiling what it lowers to, so the
  // lowering is done either way and only the PTX is looked for. Neither
  // the machine nor the level is something a unit says, and either one
  // changed is different PTX.
  std::string units =
      (architecture + " -O" + Twine(optimise) + "\n").str() + executionUnitText(module);
  if (lanes == UnitLanes::External)
    units += "function\n";
  {
    std::lock_guard<std::mutex> held(compiledPtx->mutex);
    auto cached = compiledPtx->byUnits.find(units);
    if (cached != compiledPtx->byUnits.end())
      return cached->second;
  }

  // A GPU function is only a kernel if it is said to be one, and the thing
  // that can be said to be one is the llvm.func the conversion above
  // leaves, not the func.func that went into it.
  //
  // A unit compiled with external lanes is not made a kernel. Such a unit is
  // called from a kernel that the caller launches, so it stays a function
  // that the caller links with that kernel.
  if (lanes == UnitLanes::Grid) {
    for (auto funcOp : module.getOps<LLVM::LLVMFuncOp>()) {
      if (!funcOp.getName().starts_with(executionUnitPrefix))
        continue;
      funcOp->setAttr(NVVM::NVVMDialect::getKernelFuncAttrName(),
                      UnitAttr::get(module.getContext()));
    }
  }

  auto ptx = translateToPtx(module, architecture, optimise);
  if (failed(ptx))
    return failure();

  std::lock_guard<std::mutex> held(compiledPtx->mutex);
  return compiledPtx->byUnits.try_emplace(units, std::move(*ptx)).first->second;
}

#endif // MELD_ENABLE_NVPTX
