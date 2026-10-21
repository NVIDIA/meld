//===- meld-group-range-run.cpp - A plan through the range table *- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// `meld-run` with one thing added and most things taken away: it registers
// the group table this application supplies and chooses it per group-by. No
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

cl::list<std::string> columnRanges("range",
                                   cl::desc("Say what range a column holds, "
                                            "as <column>=<low>:<slots>"),
                                   cl::value_desc("column=low:slots"));

cl::opt<Target> target("target", cl::desc("Where to run the plan"), cl::init(Target::Cpu),
                       cl::values(clEnumValN(Target::Cpu, "cpu", "This machine"),
                                  clEnumValN(Target::Gpu, "gpu", "An NVIDIA GPU")));

/// `table` again with `column` carrying the range it holds.
///
/// A column's range arrives with the column, which for a table read from
/// a connector that knows means its Arrow metadata. A CSV file knows
/// nothing, so here the command line says what the file would have, and
/// the table a plan is run over is one that carries it.
arrow::Result<std::shared_ptr<arrow::Table>> withRange(const arrow::Table &table, StringRef column,
                                                       StringRef low, StringRef slots) {
  int found = table.schema()->GetFieldIndex(column.str());
  if (found < 0)
    return arrow::Status::Invalid("no column '", column.str(), "' to give a range to");

  std::shared_ptr<arrow::Field> ranged = table.field(found)->WithMetadata(
      arrow::key_value_metadata({rangeLowMetadata, rangeSlotsMetadata}, {low.str(), slots.str()}));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Schema> schema,
                        table.schema()->SetField(found, ranged));
  return arrow::Table::Make(schema, table.columns(), table.num_rows());
}

} // namespace

int main(int argc, char **argv) {
  registerBuiltinLowering();
  registerBuiltinExecution();

  llvm::InitLLVM lifetime(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "A plan through a directly addressed group table\n");

  registerRangeGroupTable();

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

  for (StringRef binding : columnRanges) {
    auto [column, range] = binding.split('=');
    auto [low, slots] = range.split(':');
    if (column.empty() || low.empty() || slots.empty()) {
      llvm::errs() << "meld-group-range-run: expected --range <column>=<low>:<slots>, got '"
                   << binding << "'\n";
      return 1;
    }

    // Whichever of the bound tables holds the column, there being one
    // table here per plan rather than a catalog to look it up in.
    bool gave = false;
    for (auto &bound : tables) {
      arrow::Result<std::shared_ptr<arrow::Table>> ranged =
          withRange(*bound.second, column, low, slots);
      if (!ranged.ok())
        continue;
      bound.second = *ranged;
      gave = true;
    }
    if (!gave) {
      llvm::errs() << "meld-group-range-run: no bound table has a column '" << column << "'\n";
      return 1;
    }
  }

  RunOptions options;
  options.target = target;
  options.threads = 1;
  options.chooseGroupTable = rangeGroupTableChooser(tables);

  DictionaryMap dictionaries;
  FailureOr<std::vector<std::shared_ptr<arrow::Table>>> outputs =
      runPlan(*module, *inputs, tables, dictionaries, options);
  if (failed(outputs))
    return 1;

  for (const std::shared_ptr<arrow::Table> &output : *outputs)
    llvm::outs() << output->ToString() << "\n";

  return 0;
}
