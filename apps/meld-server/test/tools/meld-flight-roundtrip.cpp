//===- meld-flight-roundtrip.cpp - A query, over a real socket -----------===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// A test tool, and not a program anybody runs: Flight SQL has no command
// line client here, and a query is only served if something asks for it.
//
// The service and the client are in the one process, but the query still
// goes over gRPC on a real port, through both calls a query takes: Execute
// for the FlightInfo, then DoGet for the rows. So what this exercises is
// the protocol and not a function call.
//
// It also checks the one promise the two calls make to each other, which a
// client would otherwise discover the hard way: that the schema in the
// FlightInfo is the schema of the batches that arrive.
//
//===----------------------------------------------------------------------===//

#include "meld-builtin/Builtin.h"

#include "meldserver/FlightSqlService.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>
#include <arrow/flight/client.h>
#include <arrow/flight/server.h>
#include <arrow/flight/sql/client.h>
#include <arrow/ipc/dictionary.h>

#include <memory>
#include <string>
#include <thread>

using namespace llvm;

namespace cl = llvm::cl;
namespace flight = arrow::flight;
namespace flightsql = arrow::flight::sql;

namespace {

cl::list<std::string> queries("c",
                              cl::desc("A query to run, repeatable: each is asked of the "
                                       "one service, in order"),
                              cl::value_desc("sql"), cl::OneOrMore);

cl::list<std::string> tableBindings("table", cl::desc("Bind a table, as <name>=<path>"),
                                    cl::value_desc("name=path"));

cl::opt<std::string> substraitExtension("substrait-extension",
                                        cl::desc("Load DuckDB's Substrait extension from here"),
                                        cl::value_desc("path"));

cl::opt<int> connectTo("connect",
                       cl::desc("Ask a meld-server already listening on this port, rather "
                                "than holding a service of this program's own"),
                       cl::value_desc("port"), cl::init(0));

/// Asks the service for `query` and prints what came back. Separate from
/// the serving so that the service is shut down however this leaves.
arrow::Status ask(int port, const std::string &query) {
  ARROW_ASSIGN_OR_RAISE(flight::Location connect, flight::Location::ForGrpcTcp("127.0.0.1", port));
  ARROW_ASSIGN_OR_RAISE(auto transport, flight::FlightClient::Connect(connect));
  flightsql::FlightSqlClient client(std::move(transport));

  flight::FlightCallOptions call;
  ARROW_ASSIGN_OR_RAISE(const auto info, client.Execute(call, query));

  arrow::ipc::DictionaryMemo memo;
  ARROW_ASSIGN_OR_RAISE(const auto promised, info->GetSchema(&memo));
  outs() << "GetFlightInfo says:\n" << promised->ToString() << "\n";

  ARROW_ASSIGN_OR_RAISE(const auto rows, client.DoGet(call, info->endpoints().front().ticket));
  ARROW_ASSIGN_OR_RAISE(const auto answer, rows->ToTable());

  if (!answer->schema()->Equals(*promised))
    return arrow::Status::Invalid("the schema promised and the schema sent differ: promised ",
                                  promised->ToString(), " and sent ", answer->schema()->ToString());

  outs() << "DoGet sent:\n" << answer->ToString() << "\n";
  return arrow::Status::OK();
}

/// Asks every query of whatever is listening on `port`, and says whether
/// any was turned down.
arrow::Status askAll(int port) {
  bool refused = false;
  for (const std::string &query : queries) {
    outs() << "asking: " << query << "\n";
    if (arrow::Status asked = ask(port, query); !asked.ok()) {
      outs() << "refused: " << asked.message() << "\n";
      refused = true;
    }
    outs().flush();
  }

  if (refused)
    return arrow::Status::Invalid("a query was refused");
  return arrow::Status::OK();
}

arrow::Status run() {
  // A server of somebody else's, which is how the shipped binary gets
  // asked a question rather than only the library inside it.
  if (connectTo)
    return askAll(connectTo);

  meldserver::ServiceOptions options;
  ARROW_ASSIGN_OR_RAISE(const auto service, meldserver::FlightSqlService::open(
                                                tableBindings, substraitExtension, options));

  // Port zero, so that a test does not pick one and two tests running at
  // once do not pick the same.
  ARROW_ASSIGN_OR_RAISE(flight::Location bind, flight::Location::ForGrpcTcp("127.0.0.1", 0));
  flight::FlightServerOptions serverOptions(bind);
  ARROW_RETURN_NOT_OK(service->Init(serverOptions));

  std::thread serving([&service] { ARROW_UNUSED(service->Serve()); });

  // Every query is asked, and one that is turned down does not stop the
  // ones after it: a service that stopped serving because a client sent
  // something it could not answer would be the bug worth catching here.
  arrow::Status asked = askAll(service->port());

  ARROW_RETURN_NOT_OK(service->Shutdown());
  serving.join();
  return asked;
}

} // namespace

int main(int argc, char **argv) {
  mlir::meld::registerBuiltinLowering();
  mlir::meld::registerBuiltinExecution();

  InitLLVM lifetime(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "One query, through Flight SQL\n");

  if (arrow::Status status = run(); !status.ok()) {
    errs() << "meld-flight-roundtrip: " << status.message() << "\n";
    return 1;
  }
  return 0;
}
