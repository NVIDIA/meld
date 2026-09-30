//===- JitEngine.cpp - Compiling a plan to machine code ---------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/JitEngine.h"

#include "meld/Conversion/MeldToExecutionUnit.h"
#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Runtime/RuntimeSymbols.h"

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
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/Support/TargetSelect.h"

using namespace mlir;
using namespace mlir::meld;

void mlir::meld::registerJitDialects(DialectRegistry &registry) {
  registry.insert<MeldDialect, arith::ArithDialect, cf::ControlFlowDialect, func::FuncDialect,
                  scf::SCFDialect, LLVM::LLVMDialect>();

  // Allow the inliner to see a call and the body behind it. A dialect is
  // asked whether its operations may be inlined, and func and LLVM answer
  // only once these are registered: without them the pass runs over the
  // units and changes nothing at all.
  func::registerInlinerExtension(registry);
  LLVM::registerInlinerInterface(registry);

  registerBuiltinDialectTranslation(registry);
  registerLLVMDialectTranslation(registry);
}

JitEngine::JitEngine(std::unique_ptr<ExecutionEngine> engine) : engine(std::move(engine)) {}

JitEngine::~JitEngine() = default;

FailureOr<std::unique_ptr<JitEngine>> JitEngine::compile(ModuleOp module, unsigned optimise) {
  // Meld's own lowering leaves a mixture of arith, scf and llvm, which the
  // standard conversions finish. Nothing here is specific to Meld, which is
  // the point: the units are ordinary code by the time LLVM sees them.
  PassManager passManager(module.getContext());
  passManager.addPass(createConvertMeldToExecutionUnitPass());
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

  static std::once_flag targetsInitialised;
  std::call_once(targetsInitialised, [] {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
  });

  // The option is a function_ref, which borrows rather than owns, so what it
  // refers to has to outlive the call below and not be a temporary.
  auto transformer = makeOptimizingTransformer(optimise, /*sizeLevel=*/0,
                                               /*targetMachine=*/nullptr);

  ExecutionEngineOptions options;
  options.transformer = transformer;
  options.jitCodeGenOptLevel = llvm::CodeGenOptLevel::Aggressive;

  llvm::Expected<std::unique_ptr<ExecutionEngine>> engine =
      ExecutionEngine::create(module, options);
  if (!engine) {
    module.emitError() << "could not build a JIT engine: " << llvm::toString(engine.takeError());
    return failure();
  }

  // What a unit does not carry, it calls, and what it calls is in this
  // process already: the symbols are handed over here rather than looked
  // up, which is what keeps a plan from depending on how the program
  // running it was linked.
  (*engine)->registerSymbols([](llvm::orc::MangleAndInterner name) {
    llvm::orc::SymbolMap symbols;
    for (const RuntimeSymbol &symbol : runtimeSymbols())
      symbols[name(symbol.name)] = {llvm::orc::ExecutorAddr::fromPtr(symbol.address),
                                    llvm::JITSymbolFlags::Exported};
    return symbols;
  });

  return std::unique_ptr<JitEngine>(new JitEngine(std::move(*engine)));
}

FailureOr<ExecutionUnitFn> JitEngine::lookupUnit(unsigned index) {
  std::string name = executionUnitPrefix + std::to_string(index);
  llvm::Expected<void *> symbol = engine->lookup(name);
  if (!symbol) {
    llvm::consumeError(symbol.takeError());
    return failure();
  }
  return reinterpret_cast<ExecutionUnitFn>(*symbol);
}
