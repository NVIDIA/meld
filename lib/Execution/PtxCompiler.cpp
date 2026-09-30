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
#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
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
#include "mlir/Transforms/Passes.h"

#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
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
                                                unsigned optimise) {
  // The same conversions as the CPU runs, over a body that differs only in
  // where a lane's rows come from. What is added is the step that turns
  // the NVVM operations the lowering left into the intrinsics LLVM knows.
  PassManager passManager(module.getContext());
  passManager.addPass(createConvertMeldToExecutionUnitPass(UnitTarget::Gpu));
  passManager.addPass(createInlinerPass());
  passManager.addPass(createCanonicalizerPass());
  passManager.addPass(createCSEPass());
  passManager.addPass(createSCFToControlFlowPass());
  passManager.addPass(createConvertIndexToLLVMPass());
  passManager.addPass(createArithToLLVMConversionPass());
  passManager.addPass(createConvertControlFlowToLLVMPass());
  passManager.addPass(createConvertFuncToLLVMPass());
  passManager.addPass(createReconcileUnrealizedCastsPass());
  if (failed(passManager.run(module)))
    return failure();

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
  return ptx;
}

#endif // MELD_ENABLE_NVPTX
