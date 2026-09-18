//===- meld-run.cpp - Meld's execution driver -------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Runs a plan over Arrow inputs. The plan names the tables it reads and the
// types it reads them as; the command line says which file supplies each.
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/ArrowTable.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/FileUtilities.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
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

/// The dotted name a scan is known by, which is how `--table` names it too.
std::string tableName(NamedTableOp scanOp) {
  std::string name;
  llvm::raw_string_ostream stream(name);
  llvm::interleave(
      scanOp.getTable().getAsValueRange<StringAttr>(), stream,
      [&](StringRef part) { stream << part; }, ".");
  return name;
}

SmallVector<StringRef> columnNames(NamedTableOp scanOp) {
  return llvm::to_vector(scanOp.getColumns().getAsValueRange<StringAttr>());
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM lifetime(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "Meld execution driver\n");

  std::string errorMessage;
  std::unique_ptr<llvm::MemoryBuffer> planBuffer = openInputFile(planFilename, &errorMessage);
  if (!planBuffer) {
    llvm::errs() << "meld-run: " << errorMessage << "\n";
    return 1;
  }

  DialectRegistry registry;
  registry.insert<MeldDialect>();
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
      llvm::errs() << "meld-run: expected --table <name>=<path>, got '" << binding << "'\n";
      return 1;
    }
    pathsByTable[name] = std::string(path);
  }

  auto status = success();
  module->walk([&](NamedTableOp scanOp) {
    std::string name = tableName(scanOp);
    auto path = pathsByTable.find(name);
    if (path == pathsByTable.end()) {
      scanOp.emitError() << "no file bound to table '" << name << "'; pass --table " << name
                         << "=<path>";
      status = failure();
      return;
    }

    arrow::Result<std::shared_ptr<arrow::Schema>> schema =
        toArrowSchema(scanOp.getResult().getType(), columnNames(scanOp));
    if (!schema.ok()) {
      scanOp.emitError() << "table '" << name
                         << "' has no Arrow schema: " << schema.status().message();
      status = failure();
      return;
    }

    arrow::Result<std::shared_ptr<arrow::Table>> table = readTable(path->second, *schema);
    if (!table.ok()) {
      scanOp.emitError() << "could not read table '" << name << "' from " << path->second << ": "
                         << table.status().message();
      status = failure();
      return;
    }

    llvm::outs() << name << " = " << (*table)->ToString() << "\n";
  });

  return failed(status) ? 1 : 0;
}
