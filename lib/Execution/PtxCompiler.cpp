//===- PtxCompiler.cpp - Compiling a plan for a GPU ------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/PtxCompiler.h"

#if MELD_ENABLE_NVPTX

#include "meld/Conversion/MeldToExecutionUnit.h"
#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Execution/CompilationPipeline.h"
#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"

#include <mutex>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// The machine the PTX is for. Not the one it runs on: a driver assembles
/// PTX for whatever card it has, so this only has to be no newer than that
/// card.
constexpr const char *targetTriple = "nvptx64-nvidia-cuda";

/// NVPTX's layout, which the generated code has to agree with before it is
/// translated: a pointer is 64 bits wide here whatever the host thinks.
constexpr const char *targetDataLayout =
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-"
    "f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64";

/// The PTX compiled so far, by the units it was compiled from and the
/// machine it was compiled for.
struct PtxCache {
  std::mutex mutex;
  llvm::StringMap<std::string> byUnits;
};

llvm::ManagedStatic<PtxCache> compiledPtx;

} // namespace

void mlir::meld::registerPtxDialects(DialectRegistry &registry) {
  registry.insert<MeldDialect, arith::ArithDialect, cf::ControlFlowDialect, func::FuncDialect,
                  scf::SCFDialect, LLVM::LLVMDialect, NVVM::NVVMDialect>();

  // See the comments in the CPU version.
  func::registerInlinerExtension(registry);
  LLVM::registerInlinerInterface(registry);
  NVVM::registerInlinerInterface(registry);

  registerBuiltinDialectTranslation(registry);
  registerLLVMDialectTranslation(registry);
  registerNVVMDialectTranslation(registry);
}

FailureOr<std::string> mlir::meld::compileToPtx(ModuleOp module, StringRef architecture,
                                                const DictionaryMap *dictionaries,
                                                unsigned optimise,
                                                GroupTableChooser chooseGroupTable) {
  // The same conversions as the CPU runs, over a body that differs only in
  // where a lane's rows come from. The NVVM operations the lowering leaves
  // pass through them untouched, to be translated further down.
  PassManager passManager(module.getContext());
  buildCompilationPipeline(passManager, UnitTarget::Gpu, dictionaries, std::move(chooseGroupTable));
  if (failed(passManager.run(module)))
    return failure();

  // Lowering a plan is cheap beside compiling what it lowers to, so the
  // lowering is done either way and only the PTX is looked for. Neither
  // the machine nor the level is something a unit says, and either one
  // changed is different PTX.
  std::string units =
      (architecture + " -O" + Twine(optimise) + "\n").str() + executionUnitText(module);
  {
    std::lock_guard<std::mutex> held(compiledPtx->mutex);
    auto cached = compiledPtx->byUnits.find(units);
    if (cached != compiledPtx->byUnits.end())
      return cached->second;
  }

  // A GPU function is only a kernel if it is said to be one, and the thing
  // that can be said to be one is the llvm.func the conversion above
  // leaves, not the func.func that went into it.
  module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(),
                  StringAttr::get(module.getContext(), targetTriple));
  module->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(),
                  StringAttr::get(module.getContext(), targetDataLayout));
  for (auto funcOp : module.getOps<LLVM::LLVMFuncOp>()) {
    if (!funcOp.getName().starts_with(executionUnitPrefix))
      continue;
    funcOp->setAttr(NVVM::NVVMDialect::getKernelFuncAttrName(), UnitAttr::get(module.getContext()));
  }

  llvm::LLVMContext llvmContext;
  std::unique_ptr<llvm::Module> llvmModule = translateModuleToLLVMIR(module, llvmContext);
  if (!llvmModule)
    return module.emitError() << "could not translate the plan to LLVM IR";

  static std::once_flag targetInitialised;
  std::call_once(targetInitialised, [] {
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
  });

  std::string error;
  const llvm::Target *target = llvm::TargetRegistry::lookupTarget(targetTriple, error);
  if (!target)
    return module.emitError() << "no NVPTX target in this build: " << error;

  std::unique_ptr<llvm::TargetMachine> machine(
      target->createTargetMachine(llvm::Triple(targetTriple), architecture, /*Features=*/"",
                                  llvm::TargetOptions(), /*RM=*/std::nullopt));
  if (!machine)
    return module.emitError() << "could not target the architecture '" << architecture << "'";

  llvmModule->setTargetTriple(machine->getTargetTriple());
  llvmModule->setDataLayout(machine->createDataLayout());

  if (auto error =
          makeOptimizingTransformer(optimise, /*sizeLevel=*/0, machine.get())(llvmModule.get()))
    return module.emitError() << "could not optimise the plan: "
                              << llvm::toString(std::move(error));

  std::string ptx;
  {
    llvm::raw_string_ostream stream(ptx);
    llvm::buffer_ostream buffer(stream);
    llvm::legacy::PassManager codeGen;
    if (machine->addPassesToEmitFile(codeGen, buffer, /*DwoOut=*/nullptr,
                                     llvm::CodeGenFileType::AssemblyFile))
      return module.emitError() << "the NVPTX target cannot emit assembly";
    codeGen.run(*llvmModule);
  }

  std::lock_guard<std::mutex> held(compiledPtx->mutex);
  return compiledPtx->byUnits.try_emplace(units, std::move(ptx)).first->second;
}

#endif // MELD_ENABLE_NVPTX
