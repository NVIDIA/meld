//===- meld-group-range-run.cpp - A plan through the range table *- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// `meld-run` with one thing added and most things taken away: it registers
// the group table this application supplies and asks for it by name. No
// part of Meld can do that, the table being outside Meld, which is why this
// exists and why it is here rather than beside the library.
//
//===----------------------------------------------------------------------===//

#include "meldgrouprange/RangeGroupTable.h"

#include "meld-builtin/Builtin.h"

#include "meld/Config.h"
#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/JitEngine.h"
#include "meld/Execution/PtxCompiler.h"
#include "meld/Execution/RunPlan.h"
#include "meld/Execution/Target.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/FileUtilities.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>

using namespace mlir;
using namespace mlir::meld;

namespace cl = llvm::cl;

namespace {

cl::opt<std::string> planFilename(cl::Positional, cl::desc("<plan>"), cl::init("-"));

cl::list<std::string> tableBindings("table",
                                    cl::desc("Bind a table the plan reads to a file, "
                                             "as <name>=<path>"),
                                    cl::value_desc("name=path"));

cl::opt<int64_t> rangeLow("range-low", cl::desc("The key the table's first slot holds"),
                          cl::value_desc("n"), cl::init(0));

cl::opt<int64_t> rangeSlots("range-slots", cl::desc("How many keys the range holds"),
                            cl::value_desc("n"), cl::init(16));

cl::opt<Target> target("target", cl::desc("Where to run the plan"), cl::init(Target::Cpu),
                       cl::values(clEnumValN(Target::Cpu, "cpu", "This machine"),
                                  clEnumValN(Target::Gpu, "gpu", "An NVIDIA GPU")));

} // namespace

int main(int argc, char **argv) {
  registerBuiltinLowering();
  registerBuiltinExecution();

  llvm::InitLLVM lifetime(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "A plan through a directly addressed group table\n");

  // Read after the command line, the range being what it says.
  registerRangeGroupTable(rangeLow, rangeSlots);

  std::string errorMessage;
  std::unique_ptr<llvm::MemoryBuffer> planBuffer = openInputFile(planFilename, &errorMessage);
  if (!planBuffer) {
    llvm::errs() << "meld-group-range-run: " << errorMessage << "\n";
    return 1;
  }

  DialectRegistry registry;
  registerJitDialects(registry);
#if MELD_ENABLE_NVPTX
  registerPtxDialects(registry);
#endif
  MLIRContext context(registry);

  llvm::SourceMgr sourceManager;
  sourceManager.AddNewSourceBuffer(std::move(planBuffer), SMLoc());
  SourceMgrDiagnosticHandler diagnosticHandler(sourceManager, &context);

  OwningOpRef<ModuleOp> module = parseSourceFile<ModuleOp>(sourceManager, &context);
  if (!module)
    return 1;

  llvm::StringMap<std::string> pathsByTable;
  for (StringRef binding : tableBindings) {
    auto [name, path] = binding.split('=');
    if (path.empty()) {
      llvm::errs() << "meld-group-range-run: expected --table <name>=<path>, got '" << binding
                   << "'\n";
      return 1;
    }
    pathsByTable[name] = std::string(path);
  }

  // A plan states the type of every column it reads, so the files only have
  // to supply values.
  FailureOr<PlanInputs> inputs = planInputs(*module);
  if (failed(inputs))
    return 1;

  FailureOr<std::vector<TableInput>> bind = tablesToBind(*inputs, module->getLoc());
  if (failed(bind))
    return 1;

  llvm::StringMap<std::shared_ptr<arrow::Table>> tables;
  for (const auto &[name, schema] : *bind) {
    auto path = pathsByTable.find(name);
    if (path == pathsByTable.end()) {
      llvm::errs() << "meld-group-range-run: no file bound to table '" << name << "'\n";
      return 1;
    }

    arrow::Result<std::shared_ptr<arrow::Table>> table = readTable(path->second, schema);
    if (!table.ok()) {
      llvm::errs() << "meld-group-range-run: could not read table '" << name
                   << "': " << table.status().message() << "\n";
      return 1;
    }
    tables[name] = *table;
  }

  RunOptions options;
  options.target = target;
  options.threads = 1;
  options.groupTable = rangeGroupTableKind;

  DictionaryMap dictionaries;
  FailureOr<std::vector<std::shared_ptr<arrow::Table>>> outputs =
      runPlan(*module, *inputs, tables, dictionaries, options);
  if (failed(outputs))
    return 1;

  for (const std::shared_ptr<arrow::Table> &output : *outputs)
    llvm::outs() << output->ToString() << "\n";

  return 0;
}
