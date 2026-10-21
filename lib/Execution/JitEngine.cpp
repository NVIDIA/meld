//===- JitEngine.cpp - Compiling a plan to machine code ---------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/JitEngine.h"

#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Execution/CompilationPipeline.h"
#include "meld/Runtime/RuntimeSymbols.h"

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

#include "llvm/ADT/StringMap.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/TargetSelect.h"

#include <mutex>

using namespace mlir;
using namespace mlir::meld;

namespace {

struct NativeCodeCache {
  std::mutex mutex;
  llvm::StringMap<std::shared_ptr<JitEngine>> byUnits;
};

llvm::ManagedStatic<NativeCodeCache> nativeCode;

} // namespace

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

FailureOr<std::shared_ptr<JitEngine>> JitEngine::compile(ModuleOp module,
                                                         const DictionaryMap *dictionaries,
                                                         unsigned optimise,
                                                         GroupTableChooser chooseGroupTable) {
  PassManager passManager(module.getContext());
  buildCompilationPipeline(passManager, UnitTarget::Cpu, dictionaries, std::move(chooseGroupTable));
  if (failed(passManager.run(module)))
    return failure();

  std::string units = "-O" + std::to_string(optimise) + "\n" + executionUnitText(module);
  {
    std::lock_guard<std::mutex> held(nativeCode->mutex);
    auto cached = nativeCode->byUnits.find(units);
    if (cached != nativeCode->byUnits.end())
      return cached->second;
  }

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

  std::lock_guard<std::mutex> held(nativeCode->mutex);
  std::shared_ptr<JitEngine> &cached = nativeCode->byUnits[units];
  if (!cached)
    cached = std::shared_ptr<JitEngine>(new JitEngine(std::move(*engine)));
  return cached;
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
