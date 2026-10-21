//===- JitEngine.h - Compiling a plan to machine code -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_JITENGINE_H
#define MELD_EXECUTION_JITENGINE_H

#include "meld/Conversion/MeldToExecutionUnit.h"
#include "meld/Execution/Dictionary.h"
#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include <memory>

namespace mlir {
class ExecutionEngine;

namespace meld {

/// The compiled form of a plan: the machine code of its execution units, and
/// the memory it lives in. A unit stays callable for as long as the engine
/// that produced it does.
class JitEngine {
public:
  /// Compiles the plans in `module`, which is consumed: the plans are
  /// replaced by the code that runs them. `optimise` is LLVM's -O level,
  /// and `dictionaries` is what the plans' domains are resolved against.
  ///
  /// The machine code is kept and handed out again to anything that asks for
  /// the same units at the same level, so an engine is shared rather than
  /// owned: two plans that lower to the same units are compiled once in a
  /// process. Optimization level is part of the key.
  /// Queries differing only in the values they are written with lower to
  /// the same units; `module` carries those values away afterwards, as
  /// `LiteralBuffer.h` says.
  static FailureOr<std::shared_ptr<JitEngine>> compile(ModuleOp module,
                                                       const DictionaryMap *dictionaries = nullptr,
                                                       unsigned optimise = 3,
                                                       GroupTableChooser chooseGroupTable = {});

  ~JitEngine();

  /// The `index`th execution unit, or nothing if the plan had no such unit.
  FailureOr<ExecutionUnitFn> lookupUnit(unsigned index);

private:
  explicit JitEngine(std::unique_ptr<ExecutionEngine> engine);

  std::unique_ptr<ExecutionEngine> engine;
};

/// Registers what a plan's lowering produces and what the JIT needs to read
/// it. A context compiling a plan has to have been built from this.
void registerJitDialects(DialectRegistry &registry);

} // namespace meld
} // namespace mlir

#endif // MELD_EXECUTION_JITENGINE_H
