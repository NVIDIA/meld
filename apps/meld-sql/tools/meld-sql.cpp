//===- meld-sql.cpp - Running SQL on Meld ----------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The whole of the application, in order: the files bound on the command
// line are read for their columns, the columns are declared to DuckDB,
// DuckDB plans the query, the Substrait plan it answers with is imported
// as a meld plan, and Meld compiles and runs it over the same files.
//
// From `meld-run` down this is the same program: the plan says what it
// reads and at which types, `planInputs` reports it, and `runPlan` runs it.
// So `--emit-mlir` writes a plan `meld-run` will take, and the two answer
// alike.
//
//===----------------------------------------------------------------------===//

#include "meldsql/Catalog.h"
#include "meldsql/Error.h"
#include "meldsql/SqlPlanner.h"
#include "meldsql/SubstraitImporter.h"

#include "meldstore/FixtureDictionary.h"

#include "meld-builtin/Builtin.h"

#include "meld/Config.h"
#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/Dictionary.h"
#include "meld/Execution/FragmentCache.h"
#include "meld/Execution/JitEngine.h"
#include "meld/Execution/PtxCompiler.h"
#include "meld/Execution/RunPlan.h"
#include "meld/Execution/Target.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>

#include <thread>

using namespace llvm;
using namespace mlir;
using namespace mlir::meld;

namespace cl = llvm::cl;

namespace {

cl::opt<std::string> queryFilename(cl::Positional, cl::desc("<query file>"), cl::init(""));

cl::opt<std::string> command("c", cl::desc("The query to run, rather than reading one"),
                             cl::value_desc("sql"));

cl::list<std::string> tableBindings("table",
                                    cl::desc("Bind a table the query reads to a file, "
                                             "as <name>=<path>"),
                                    cl::value_desc("name=path"));

cl::opt<std::string>
    outputFilename("o",
                   cl::desc("Write the result to this file as Arrow IPC, rather than "
                            "printing it"),
                   cl::value_desc("path"));

cl::opt<bool> emitSubstrait("emit-substrait",
                            cl::desc("Print the Substrait plan the query was planned to, "
                                     "and stop"));

cl::opt<bool> emitMlir("emit-mlir",
                       cl::desc("Print the meld plan the query was imported as, and stop. "
                                "What comes out is what meld-run takes"));

cl::opt<bool> optimize("optimize",
                       cl::desc("Let DuckDB optimize the plan. Off by default: the tables it "
                                "is given are empty declarations, and an optimizer that "
                                "believes a table has no rows will replace the scan of it "
                                "with nothing"));

cl::opt<std::string>
    substraitExtension("substrait-extension",
                       cl::desc("Load DuckDB's Substrait extension from this file, rather "
                                "than installing it from the community repository"),
                       cl::value_desc("path"));

cl::opt<bool> checkPlanner("check-planner",
                           cl::desc("Report whether the planner can be started at all, and "
                                    "stop. For a test suite deciding what it can run"),
                           cl::Hidden);

cl::opt<unsigned> jobCount("jobs",
                           cl::desc("How many calls of a unit to run a table in on the cpu "
                                    "target, each over a share of its fragments (0 for as "
                                    "many as the machine has cores)"),
                           cl::value_desc("n"), cl::init(0));

cl::opt<int64_t>
    chunkRows("chunk-rows",
              cl::desc("Split the input into fragments of at most this many rows (0 to "
                       "take the chunks the input has). A call reads every fragment it "
                       "is given, so this does not decide how many calls there are"),
              cl::value_desc("n"), cl::init(0));

cl::opt<Target> target(
    "target", cl::desc("Where to run the query"), cl::init(Target::Cpu),
    cl::values(clEnumValN(Target::Cpu, "cpu", "Meld's own code, on this machine"),
               clEnumValN(Target::Gpu, "gpu", "Meld's own code, compiled to PTX for an NVIDIA GPU"),
               clEnumValN(Target::Cudf, "cudf", "cuDF's kernels, on an NVIDIA GPU")));

cl::opt<unsigned> blockSize("gpu-block-size",
                            cl::desc("Threads per block on the gpu target (0 to choose one)"),
                            cl::value_desc("n"), cl::init(0));

cl::opt<unsigned> gridSize("gpu-grid-size",
                           cl::desc("Blocks per launch on the gpu target (0 to choose one)"),
                           cl::value_desc("n"), cl::init(0));

cl::opt<int64_t>
    fragmentCacheBytes("fragment-cache-bytes",
                       cl::desc("Keep at most this many bytes of fragment columns in this "
                                "machine's memory, for a later query to find rather than "
                                "lay out again (-1 for a share of what the machine has, 0 "
                                "to keep none)"),
                       cl::value_desc("n"), cl::init(-1));

cl::opt<int64_t>
    gpuFragmentCacheBytes("gpu-fragment-cache-bytes",
                          cl::desc("Keep at most this many bytes of fragment columns on each "
                                   "GPU, for a later query to find rather than copy over "
                                   "again (-1 for a share of what the card has free, 0 to "
                                   "keep none)"),
                          cl::value_desc("n"), cl::init(-1));

cl::opt<bool> printFragmentCache("print-fragment-cache",
                                 cl::desc("Report what the fragment caches were asked for and "
                                          "are holding, after running"));

/// The query to run: the one on the command line, or the contents of the
/// file named, or what arrived on standard input.
Expected<std::string> readQuery() {
  if (!command.empty() && !queryFilename.empty())
    return meldsql::fail("pass a query with -c or a file holding one, and not both");
  if (!command.empty())
    return command.getValue();

  ErrorOr<std::unique_ptr<MemoryBuffer>> buffer =
      MemoryBuffer::getFileOrSTDIN(queryFilename.empty() ? "-" : queryFilename.getValue());
  if (!buffer)
    return meldsql::fail("could not read the query: " + buffer.getError().message());
  return (*buffer)->getBuffer().str();
}

/// The storage holding the strings a code column's codes stand for.
Expected<meldstore::FixtureStore> openStore() {
  arrow::Result<meldstore::FixtureStore> store = meldstore::FixtureStore::open();
  if (!store.ok())
    return meldsql::fail("could not open the storage: " + store.status().message());
  return std::move(*store);
}

/// Runs everything, so that a failure anywhere is one error to report.
Error run() {
  Expected<std::unique_ptr<meldsql::SqlPlanner>> planner =
      meldsql::SqlPlanner::open(substraitExtension);
  if (!planner)
    return planner.takeError();
  if (checkPlanner)
    return Error::success();

  Expected<std::string> query = readQuery();
  if (!query)
    return query.takeError();

  meldsql::Catalog catalog;
  for (StringRef binding : tableBindings)
    if (Error error = catalog.bind(binding))
      return error;
  if (Error error = catalog.describeIn(**planner))
    return error;

  Expected<std::string> substrait = (*planner)->substraitFor(*query, optimize);
  if (!substrait)
    return substrait.takeError();
  if (emitSubstrait) {
    outs() << *substrait << "\n";
    return Error::success();
  }

  DialectRegistry registry;
  registerJitDialects(registry);
#if MELD_ENABLE_NVPTX
  registerPtxDialects(registry);
#endif
  MLIRContext context(registry);

  Expected<OwningOpRef<ModuleOp>> module = meldsql::importSubstrait(*substrait, catalog, context);
  if (!module)
    return module.takeError();

  if (emitMlir) {
    (*module)->print(outs());
    outs() << "\n";
    return Error::success();
  }

  // From here on this is what meld-run does, because from here on there is
  // nothing left of SQL: a plan states the type of every column it reads,
  // and the files only have to supply the values.
  FailureOr<PlanInputs> inputs = planInputs(**module);
  if (failed(inputs))
    return meldsql::fail("could not read what the plan reads");

  // One file is read per table however many roots read it, with every
  // column any of them asks for: a root that reads fewer, or reads them in
  // another order, is given its own view of the one table.
  FailureOr<std::vector<TableInput>> bind = tablesToBind(*inputs, (*module)->getLoc());
  if (failed(bind))
    return meldsql::fail("the plan's roots cannot read one bound table");

  StringMap<std::shared_ptr<arrow::Table>> tables;
  for (const auto &[name, schema] : *bind) {
    const meldsql::Table *bound = catalog.find(name);
    if (!bound)
      return meldsql::fail("the plan reads '" + name + "', which no --table binds");

    arrow::Result<std::shared_ptr<arrow::Table>> table = readTable(bound->path, schema);
    if (!table.ok())
      return meldsql::fail("could not read '" + name + "' from " + bound->path + ": " +
                           table.status().message());
    tables[name] = *table;
  }

  RunOptions options;
  options.target = target;
  options.threads =
      jobCount ? jobCount.getValue() : std::max(1u, std::thread::hardware_concurrency());
  options.chunkRows = chunkRows;
  options.blockSize = blockSize;
  options.gridSize = gridSize;
  if (fragmentCacheBytes >= 0)
    options.hostFragmentCacheBytes = fragmentCacheBytes;
  if (gpuFragmentCacheBytes >= 0)
    options.deviceFragmentCacheBytes = gpuFragmentCacheBytes;

  // Every domain the storage holds, because a plan that names one names it
  // by the same name the storage does and there is nothing else to look it
  // up in. Which columns are codes was settled when the files were read.
  Expected<meldstore::FixtureStore> store = openStore();
  if (!store)
    return store.takeError();
  DictionaryMap dictionaries;
  for (const std::shared_ptr<meldstore::FixtureDictionary> &dictionary : store->dictionaries())
    dictionaries[dictionary->domain()] = dictionary;

  FailureOr<std::vector<std::shared_ptr<arrow::Table>>> outputs =
      runPlan(**module, *inputs, tables, dictionaries, options);
  if (failed(outputs))
    return meldsql::fail("could not run the query");

  for (const std::shared_ptr<arrow::Table> &output : *outputs) {
    if (outputFilename.empty()) {
      outs() << "\n" << output->ToString() << "\n";
      continue;
    }
    if (arrow::Status status = writeTable(outputFilename, *output); !status.ok())
      return meldsql::fail("could not write " + outputFilename + ": " + status.message());
  }

  // After the answer, because the answer is what was asked for.
  if (printFragmentCache)
    outs() << fragmentCacheReport();
  return Error::success();
}

} // namespace

int main(int argc, char **argv) {
  registerBuiltinLowering();
  registerBuiltinExecution();

  InitLLVM lifetime(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "SQL on Meld\n");

  if (Error error = run()) {
    logAllUnhandledErrors(std::move(error), errs(), "meld-sql: ");
    return 1;
  }
  return 0;
}
