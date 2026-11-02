//===- meld-colstore.cpp - Writes tables to a store, runs on them -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// `write` stores the tables a plan reads, some of their columns encoded;
// `run` runs a plan over stores, reading encoded columns as they are kept.
//
//===----------------------------------------------------------------------===//

#include "meldcolstore/ColumnStore.h"

#include "meld-builtin/Builtin.h"

#include "meld/Config.h"
#include "meld/Dialect/Codec/IR/CodecOps.h"
#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/DeviceAnswer.h"
#include "meld/Execution/JitEngine.h"
#include "meld/Execution/PtxCompiler.h"
#include "meld/Execution/RunPlan.h"
#include "meld/Execution/Target.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>

using namespace mlir;
using namespace mlir::meld;
using namespace meldcolstore;

namespace cl = llvm::cl;

namespace {

cl::SubCommand writeCommand("write", "Store the tables a plan reads");
cl::SubCommand runCommand("run", "Run a plan over stored tables");

cl::opt<std::string> planFilename(cl::Positional, cl::desc("<plan>"), cl::Required,
                                  cl::sub(writeCommand), cl::sub(runCommand));

cl::opt<std::string> storeDirectory("store",
                                    cl::desc("The directory the stores are in, one directory "
                                             "per table, named for it"),
                                    cl::value_desc("path"), cl::Required, cl::sub(writeCommand),
                                    cl::sub(runCommand));

cl::list<std::string> tableBindings("table",
                                    cl::desc("Read a table the plan reads from a file, as "
                                             "<name>=<path>"),
                                    cl::value_desc("name=path"), cl::sub(writeCommand));

cl::opt<std::string> schemesFilename("codec-schemes",
                                     cl::desc("Read the codec.scheme ops --encode names from "
                                              "this file"),
                                     cl::value_desc("path"), cl::sub(writeCommand));

cl::list<std::string> encodings("encode",
                                cl::desc("Store a column encoded by a scheme of "
                                         "--codec-schemes, as <table>.<column>=<scheme>"),
                                cl::value_desc("table.column=scheme"), cl::sub(writeCommand));

cl::opt<Target> target("target", cl::desc("Where to run the plan"), cl::init(Target::Cpu),
                       cl::values(clEnumValN(Target::Cpu, "cpu", "On this machine"),
                                  clEnumValN(Target::Gpu, "gpu", "On an NVIDIA GPU")),
                       cl::sub(runCommand));

cl::opt<int64_t> chunkRows("chunk-rows",
                           cl::desc("Split the input into fragments of at most this many rows"),
                           cl::value_desc("n"), cl::init(0), cl::sub(runCommand));

#if MELD_ENABLE_CUDA
cl::opt<bool> deviceInputs("device-inputs",
                           cl::desc("Copy the stored tables to the GPU before running"),
                           cl::sub(runCommand));
#endif

int fail(const Twine &message) {
  llvm::errs() << "meld-colstore: " << message << "\n";
  return 1;
}

std::string storeOf(StringRef table) {
  SmallString<256> path(storeDirectory);
  llvm::sys::path::append(path, table);
  return std::string(path);
}

int write(ModuleOp module, MLIRContext &context) {
  llvm::StringMap<std::string> pathsByTable;
  for (StringRef binding : tableBindings) {
    auto [name, path] = binding.split('=');
    if (path.empty())
      return fail("expected --table <name>=<path>, got '" + binding + "'");
    pathsByTable[name] = path.str();
  }

  OwningOpRef<ModuleOp> schemes;
  if (!schemesFilename.empty()) {
    schemes = parseSourceFile<ModuleOp>(schemesFilename, ParserConfig(&context));
    if (!schemes)
      return 1;
  }

  llvm::StringMap<std::vector<ColumnScheme>> schemesByTable;
  for (StringRef encoding : encodings) {
    auto [column, schemeName] = encoding.split('=');
    auto [table, columnName] = column.rsplit('.');
    if (schemeName.empty() || columnName.empty())
      return fail("expected --encode <table>.<column>=<scheme>, got '" + encoding + "'");
    schemeName.consume_front("@");
    auto schemeOp =
        schemes
            ? dyn_cast_or_null<codec::SchemeOp>(SymbolTable::lookupSymbolIn(*schemes, schemeName))
            : codec::SchemeOp();
    if (!schemeOp)
      return fail("no codec.scheme @" + schemeName + " in --codec-schemes");
    schemesByTable[table].push_back({columnName.str(), schemeOp});
  }

  auto inputs = planInputs(module);
  if (failed(inputs))
    return 1;
  auto bind = tablesToBind(*inputs, module.getLoc());
  if (failed(bind))
    return 1;

  for (const auto &[name, schema] : *bind) {
    auto path = pathsByTable.find(name);
    if (path == pathsByTable.end())
      return fail("no file for table '" + name + "'; pass --table " + name + "=<path>");
    auto table = readTable(path->second, schema);
    if (!table.ok())
      return fail("could not read table '" + name + "': " + table.status().message());
    if (arrow::Status written =
            writeStore(storeOf(name), name, **table, schemesByTable.lookup(name));
        !written.ok())
      return fail("could not store table '" + name + "': " + written.message());
  }
  return 0;
}

int run(ModuleOp module, MLIRContext &context) {
  auto inputs = planInputs(module);
  if (failed(inputs))
    return 1;
  auto bind = tablesToBind(*inputs, module.getLoc());
  if (failed(bind))
    return 1;

  llvm::StringMap<BoundTable> tables;
  for (const auto &[name, schema] : *bind) {
    auto stored = readStore(storeOf(name), context);
    if (!stored.ok())
      return fail("could not read the store of '" + name + "': " + stored.status().message());
    if (stored->name != name)
      return fail("the store of '" + name + "' holds table '" + stored->name + "'");
    BoundTable table = std::move(stored->table);
#if MELD_ENABLE_CUDA
    if (deviceInputs) {
      auto onCard = tableToDevice(table);
      if (!onCard.ok())
        return fail("could not copy '" + name + "' to the GPU: " + onCard.status().message());
      table = std::move(*onCard);
    }
#endif
    tables[name] = std::move(table);
  }

  RunOptions options;
  options.target = target;
  options.chunkRows = chunkRows;
  auto outputs = runPlan(module, *inputs, tables, /*dictionaries=*/{}, options);
  if (failed(outputs))
    return 1;
  for (const auto &output : *outputs)
    llvm::outs() << output->ToString() << "\n";
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  registerBuiltinLowering();
  registerBuiltinExecution();

  llvm::InitLLVM lifetime(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "Meld's column store\n");

  DialectRegistry registry;
  registerJitDialects(registry);
#if MELD_ENABLE_NVPTX
  registerPtxDialects(registry);
#endif
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  auto module = parseSourceFile<ModuleOp>(planFilename, ParserConfig(&context));
  if (!module)
    return 1;

  if (writeCommand)
    return write(*module, context);
  if (runCommand)
    return run(*module, context);
  return fail("expected a command: write or run");
}
