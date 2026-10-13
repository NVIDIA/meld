//===- FlightSqlService.cpp - SQL on Meld, over Flight SQL ---------------===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meldserver/FlightSqlService.h"

#include "meldsql/Catalog.h"
#include "meldsql/SqlPlanner.h"
#include "meldsql/SubstraitImporter.h"

#include "meldstore/FixtureDictionary.h"

#include "meld/Config.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/AnswerDecode.h"
#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/Dictionary.h"
#include "meld/Execution/JitEngine.h"
#include "meld/Execution/PtxCompiler.h"
#include "meld/Execution/RunPlan.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <arrow/api.h>
#include <arrow/flight/server.h>

#include <mutex>
#include <optional>
#include <thread>
#include <utility>

using namespace llvm;
using namespace mlir;
using namespace mlir::meld;

namespace flight = arrow::flight;
namespace flightsql = arrow::flight::sql;

namespace {

/// An `llvm::Error` as the Status a Flight call answers with. Invalid, and
/// not some other code, because everything reported this way is something
/// wrong with the query: a name that resolves to nothing, a clause Meld
/// has no reading of, a file that does not hold what the query asks for.
/// gRPC carries it to the client as INVALID_ARGUMENT.
arrow::Status asStatus(Error error) { return arrow::Status::Invalid(toString(std::move(error))); }

/// A context for one request's plan to live in.
///
/// One per request rather than one for the service: a context is what
/// holds the plan, and two requests compiling two plans at once have no
/// business sharing it. It is also what makes a diagnostic handler
/// per-request, since the handler belongs to the context.
std::unique_ptr<MLIRContext> openContext() {
  DialectRegistry registry;
  registerJitDialects(registry);
#if MELD_ENABLE_NVPTX
  registerPtxDialects(registry);
#endif
  return std::make_unique<MLIRContext>(registry);
}

/// The root a plan answers with, of which there has to be exactly one: a
/// Flight stream is one table, and a plan with two roots has two answers
/// and no way to say which this is.
arrow::Result<RootOp> theRootOf(ModuleOp module) {
  SmallVector<RootOp> roots;
  for (auto planOp : module.getOps<PlanOp>())
    for (const auto rootOp : planOp.getBody().getOps<RootOp>())
      roots.push_back(rootOp);

  if (roots.size() != 1)
    return arrow::Status::Invalid("the query has ", roots.size(),
                                  " results, and a Flight stream carries one");
  return roots.front();
}

/// The schema `rootOp` answers with, which is known before anything runs.
///
/// A column held as codes is answered as the strings they stand for, since
/// `runPlan` decodes before the answer leaves, so the schema says utf8
/// where the plan says a domain's codes. Getting this wrong would be a
/// client told one thing in the FlightInfo and sent another in the batches.
arrow::Result<std::shared_ptr<arrow::Schema>> answerSchemaOf(RootOp rootOp,
                                                             const DictionaryMap &dictionaries) {
  const auto names = to_vector(rootOp.getNames().getAsValueRange<StringAttr>());
  ARROW_ASSIGN_OR_RAISE(auto schema, toArrowSchema(rootOp.getRelationType(), names));

  for (const DecodedColumn &decoded : decodedColumnsOf(rootOp.getRelationType(), dictionaries)) {
    auto column = static_cast<int>(decoded.column);
    ARROW_ASSIGN_OR_RAISE(schema,
                          schema->SetField(column, schema->field(column)->WithType(arrow::utf8())));
  }
  return schema;
}

} // namespace

//===----------------------------------------------------------------------===//
// The service's own state
//===----------------------------------------------------------------------===//

struct meldserver::FlightSqlService::State {
  /// DuckDB, which plans every query. One connection, so one query is
  /// planned at a time; see `substraitFor` below.
  std::unique_ptr<meldsql::SqlPlanner> planner;

  /// The tables a query may read, fixed when the service opened.
  meldsql::Catalog catalog;

  /// The strings the code columns' codes stand for, and the storage they
  /// are read out of, which outlives every query that decodes with them.
  std::optional<meldstore::FixtureStore> store;
  DictionaryMap dictionaries;

  ServiceOptions options;

  /// Held while DuckDB plans. A connection is not two callers' to use at
  /// once, and planning is microseconds against a query that is
  /// milliseconds and up, so this is a lock rather than a connection pool.
  /// Running a plan is outside it, which is where the time goes and where
  /// two queries do overlap.
  std::mutex planning;

  /// The Substrait DuckDB plans `sql` to.
  arrow::Result<std::string> substraitFor(StringRef sql) {
    std::lock_guard<std::mutex> held(planning);
    // The optimizer is off for the reason meld-sql has it off: the tables
    // DuckDB holds are declarations with no rows, and an optimizer that
    // believes a table is empty replaces the scan of it with nothing.
    auto substrait = planner->substraitFor(sql, /*optimize=*/false);
    if (!substrait)
      return asStatus(substrait.takeError());
    return std::move(*substrait);
  }

  RunOptions runOptions() const {
    RunOptions run;
    run.target = options.target;
    run.threads =
        options.threads ? options.threads : std::max(1u, std::thread::hardware_concurrency());
    run.chunkRows = options.chunkRows;
    return run;
  }
};

//===----------------------------------------------------------------------===//
// Opening
//===----------------------------------------------------------------------===//

meldserver::FlightSqlService::FlightSqlService(std::unique_ptr<State> state)
    : state(std::move(state)) {}

meldserver::FlightSqlService::~FlightSqlService() = default;

arrow::Result<std::shared_ptr<meldserver::FlightSqlService>>
meldserver::FlightSqlService::open(ArrayRef<std::string> tableBindings,
                                   StringRef substraitExtension, const ServiceOptions &options) {
  auto state = std::make_unique<State>();
  state->options = options;

  auto planner = meldsql::SqlPlanner::open(substraitExtension);
  if (!planner)
    return asStatus(planner.takeError());
  state->planner = std::move(*planner);

  for (const std::string &binding : tableBindings)
    if (Error error = state->catalog.bind(binding))
      return asStatus(std::move(error));
  if (Error error = state->catalog.describeIn(*state->planner))
    return asStatus(std::move(error));

  // Every domain the storage holds, because a plan names one by the name
  // the storage does and there is nothing else to look it up in.
  const auto store = meldstore::FixtureStore::open();
  if (!store.ok())
    return store.status();
  state->store = std::move(*store);
  for (const auto &dictionary : state->store->dictionaries())
    state->dictionaries[dictionary->domain()] = dictionary;

  return std::shared_ptr<FlightSqlService>(new FlightSqlService(std::move(state)));
}

//===----------------------------------------------------------------------===//
// Describing a query
//===----------------------------------------------------------------------===//

arrow::Result<std::unique_ptr<flight::FlightInfo>>
meldserver::FlightSqlService::GetFlightInfoStatement(const flight::ServerCallContext &,
                                                     const flightsql::StatementQuery &command,
                                                     const flight::FlightDescriptor &descriptor) {
  const auto context = openContext();

  // What the import and the plan's own verification report, kept rather
  // than printed: this is a request's reason for being turned down, and it
  // belongs in the client's error and not in the service's terminal.
  std::string reported;
  ScopedDiagnosticHandler capture(context.get(), [&reported](Diagnostic &diagnostic) {
    reported += diagnostic.str();
    reported += "\n";
    return success();
  });

  ARROW_ASSIGN_OR_RAISE(std::string substrait, state->substraitFor(command.query));

  auto module = meldsql::importSubstrait(substrait, state->catalog, *context);
  if (!module)
    return asStatus(module.takeError());

  ARROW_ASSIGN_OR_RAISE(RootOp rootOp, theRootOf(**module));
  const auto schema = answerSchemaOf(rootOp, state->dictionaries);
  if (!schema.ok())
    return reported.empty() ? schema.status()
                            : arrow::Status::Invalid(schema.status().message(), ": ", reported);

  // The ticket is the query, which is what lets the service keep nothing
  // between this call and the one that runs it.
  ARROW_ASSIGN_OR_RAISE(std::string handle, flightsql::CreateStatementQueryTicket(command.query));
  flight::FlightEndpoint endpoint;
  endpoint.ticket = flight::Ticket{std::move(handle)};

  // How many rows and bytes is not known without running the query, and
  // saying so is what -1 is for.
  ARROW_ASSIGN_OR_RAISE(flight::FlightInfo info,
                        flight::FlightInfo::Make(**schema, descriptor, {endpoint},
                                                 /*total_records=*/-1, /*total_bytes=*/-1));
  return std::make_unique<flight::FlightInfo>(std::move(info));
}

//===----------------------------------------------------------------------===//
// Running a query
//===----------------------------------------------------------------------===//

arrow::Result<std::unique_ptr<flight::FlightDataStream>>
meldserver::FlightSqlService::DoGetStatement(const flight::ServerCallContext &,
                                             const flightsql::StatementQueryTicket &command) {
  std::unique_ptr<MLIRContext> context = openContext();

  std::string reported;
  ScopedDiagnosticHandler capture(context.get(), [&reported](Diagnostic &diagnostic) {
    reported += diagnostic.str();
    reported += "\n";
    return success();
  });

  // The query the ticket carries, planned again rather than looked up.
  const std::string &query = command.statement_handle;
  ARROW_ASSIGN_OR_RAISE(std::string substrait, state->substraitFor(query));

  auto module = meldsql::importSubstrait(substrait, state->catalog, *context);
  if (!module)
    return asStatus(module.takeError());

  // From here this is what meld-sql does, because from here there is
  // nothing left of SQL: the plan states what it reads and at which types,
  // and the files only have to supply the values.
  const auto inputs = planInputs(**module);
  if (failed(inputs))
    return arrow::Status::Invalid("could not read what the query reads: ", reported);

  const auto bind = tablesToBind(*inputs, (*module)->getLoc());
  if (failed(bind))
    return arrow::Status::Invalid("the query's results cannot read one bound table: ", reported);

  // Read per query, which is the thing to fix first if this is ever to be
  // quick: a fresh read is fresh Arrow buffers, and the fragment caches
  // recognise a fragment by the buffers its rows came out of, so nothing a
  // previous query laid out or copied to a card is found again.
  StringMap<std::shared_ptr<arrow::Table>> tables;
  for (const auto &[name, schema] : *bind) {
    const meldsql::Table *bound = state->catalog.find(name);
    if (!bound)
      return arrow::Status::Invalid("the query reads '", name, "', which no table is bound to");

    ARROW_ASSIGN_OR_RAISE(tables[name], readTable(bound->path, schema));
  }

  const auto answers = runPlan(**module, *inputs, tables, state->dictionaries, state->runOptions());
  if (failed(answers))
    return arrow::Status::Invalid("could not run the query: ", reported);
  if (answers->size() != 1)
    return arrow::Status::Invalid("the query answered with ", answers->size(),
                                  " results, and a Flight stream carries one");

  // The reader owns the answer, so it lives as long as the client is
  // reading it rather than as long as this call.
  auto rows = std::make_shared<arrow::TableBatchReader>(answers->front());
  return std::make_unique<flight::RecordBatchStream>(rows);
}
