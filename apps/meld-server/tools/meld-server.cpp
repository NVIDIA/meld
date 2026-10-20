//===- meld-server.cpp - Serving SQL on Meld over Flight SQL -------------===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The command line and the socket. What a query does once it arrives is in
// `lib/FlightSqlService.cpp`.
//
//===----------------------------------------------------------------------===//

#include "meldserver/FlightSqlService.h"

#include "meld-builtin/Builtin.h"

#include "meld/Execution/Target.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/flight/server.h>

#include <csignal>
#include <string>
#include <vector>

using namespace llvm;
using namespace mlir::meld;

namespace cl = llvm::cl;
namespace flight = arrow::flight;

namespace {

cl::list<std::string> tableBindings("table",
                                    cl::desc("Bind a table a query may read to a file, "
                                             "as <name>=<path>"),
                                    cl::value_desc("name=path"));

cl::opt<std::string> host("host", cl::desc("The address to listen on"), cl::value_desc("address"),
                          cl::init("127.0.0.1"));

cl::opt<int> port("port", cl::desc("The port to listen on (0 to be given one)"),
                  cl::value_desc("n"), cl::init(31337));

cl::opt<Target> target(
    "target", cl::desc("Where to run every query"), cl::init(Target::Cpu),
    cl::values(clEnumValN(Target::Cpu, "cpu", "Meld's own code, on this machine"),
               clEnumValN(Target::Gpu, "gpu", "Meld's own code, compiled to PTX for an NVIDIA GPU"),
               clEnumValN(Target::Cudf, "cudf", "cuDF's kernels, on an NVIDIA GPU")));

cl::opt<unsigned> jobCount("jobs",
                           cl::desc("How many calls of a unit to run a table in, per query "
                                    "(0 for as many as the machine has cores)"),
                           cl::value_desc("n"), cl::init(0));

cl::opt<int64_t> chunkRows("chunk-rows",
                           cl::desc("Split the input into fragments of at most this many rows "
                                    "(0 to take the chunks the input has)"),
                           cl::value_desc("n"), cl::init(0));

cl::opt<std::string>
    substraitExtension("substrait-extension",
                       cl::desc("Load DuckDB's Substrait extension from this file, rather "
                                "than installing it from the community repository"),
                       cl::value_desc("path"));

arrow::Status serve() {
  meldserver::ServiceOptions options;
  options.target = target;
  options.threads = jobCount;
  options.chunkRows = chunkRows;

  ARROW_ASSIGN_OR_RAISE(const auto service, meldserver::FlightSqlService::open(
                                                tableBindings, substraitExtension, options));

  ARROW_ASSIGN_OR_RAISE(flight::Location bind, flight::Location::ForGrpcTcp(host, port));
  flight::FlightServerOptions serverOptions(bind);
  ARROW_RETURN_NOT_OK(service->Init(serverOptions));

  outs() << "meld-server: listening on " << host << ":" << service->port() << "\n";
  for (const std::string &binding : tableBindings)
    outs() << "meld-server: serving " << binding << "\n";
  outs().flush();

  // Until a signal says otherwise, which is what Ctrl-C does here.
  ARROW_RETURN_NOT_OK(service->SetShutdownOnSignals({SIGINT, SIGTERM}));
  return service->Serve();
}

} // namespace

int main(int argc, char **argv) {
  registerBuiltinLowering();
  registerBuiltinExecution();

  InitLLVM lifetime(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "SQL on Meld, over Arrow Flight SQL\n");

  if (arrow::Status status = serve(); !status.ok()) {
    errs() << "meld-server: " << status.message() << "\n";
    return 1;
  }
  return 0;
}
