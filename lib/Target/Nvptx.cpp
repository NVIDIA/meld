//===- Nvptx.cpp - Translating LLVM-dialect kernels to PTX ------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Target/Nvptx.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"

#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"

#include <mutex>

using namespace mlir;

namespace {

constexpr const char *targetTriple = "nvptx64-nvidia-cuda";

/// Set before translation, so 64-bit pointers whatever the host.
constexpr const char *targetDataLayout =
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-"
    "f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64";

} // namespace

void mlir::meld::registerNvptxTranslations(DialectRegistry &registry) {
  registerBuiltinDialectTranslation(registry);
  registerLLVMDialectTranslation(registry);
  registerNVVMDialectTranslation(registry);
}

FailureOr<std::string> mlir::meld::translateToPtx(ModuleOp module, StringRef architecture,
                                                  unsigned optimise) {
  module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(),
                  StringAttr::get(module.getContext(), targetTriple));
  module->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(),
                  StringAttr::get(module.getContext(), targetDataLayout));

  llvm::LLVMContext llvmContext;
  auto llvmModule = translateModuleToLLVMIR(module, llvmContext);
  if (!llvmModule)
    return module.emitError() << "could not translate the module to LLVM IR";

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
    return module.emitError() << "could not optimise the module: "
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
