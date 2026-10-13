//===- FlightSqlService.h - SQL on Meld, over Flight SQL -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Arrow Flight SQL, answered by meld-sql's front end and Meld's runtime: a
// query arrives as text, DuckDB plans it, the plan is imported as a
// `meld.plan`, Meld runs it, and the answer goes back as the Arrow it
// already was. Flight SQL's wire format is Arrow IPC, so nothing is
// converted on the way out.
//
// Two endpoints are implemented, which are the two a query needs:
// `GetFlightInfoStatement` says what the answer will look like, and
// `DoGetStatement` produces it. Every other endpoint is the base class's,
// which is to say unimplemented — no prepared statements, no transactions,
// no catalog browsing — so a client that needs one of those is turned down
// rather than answered. That is enough for sending a query and reading the
// result, and it is deliberately all this does.
//
// Nothing is remembered between the two calls. A ticket carries the query
// it came from, so `DoGetStatement` plans again rather than finding an
// answer put aside for it: there is no session, nothing to expire, and no
// answer held in memory between two round trips. Planning twice costs
// microseconds against a query that costs milliseconds and up.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_SERVER_FLIGHTSQLSERVICE_H
#define MELD_SERVER_FLIGHTSQLSERVICE_H

#include "meld/Execution/Target.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <arrow/flight/sql/server.h>

#include <cstdint>
#include <memory>
#include <string>

namespace meldserver {

/// How every query this serves is run.
///
/// One setting for the service and not one per query, because nothing on
/// the wire says: Flight SQL carries a query, not instructions for running
/// it. Where a plan runs is the operator's to choose, as it is for
/// `meld-run`.
struct ServiceOptions {
  /// Where the execution units run.
  mlir::meld::Target target = mlir::meld::Target::Cpu;

  /// How many calls of a unit a table is run in, or zero for one per core.
  ///
  /// This is per query, and queries here run side by side, so a busy
  /// service asks for more threads than the machine has. It is left that
  /// way on purpose: admission control is a thing this does not have, and
  /// a number pulled out of the air would hide that rather than fix it.
  unsigned threads = 0;

  /// The most rows a fragment may have, or zero to take them as they are.
  int64_t chunkRows = 0;
};

/// Serves SQL over Arrow Flight SQL by planning it with DuckDB and running
/// it on Meld.
class FlightSqlService : public arrow::flight::sql::FlightSqlServerBase {
public:
  /// Opens the planner, binds each `<name>=<path>` of `tableBindings` and
  /// reads the columns of the files they name, which is the whole of the
  /// catalog: the tables are fixed when the service opens and a query may
  /// read those and no others.
  ///
  /// `substraitExtension` names DuckDB's Substrait extension to load, or
  /// is empty to install it from the community repository.
  static arrow::Result<std::shared_ptr<FlightSqlService>>
  open(llvm::ArrayRef<std::string> tableBindings, llvm::StringRef substraitExtension,
       const ServiceOptions &options);

  ~FlightSqlService() override;

  /// The schema of what `command` would answer with, without running it.
  ///
  /// A plan states the type of every column it reads and every column it
  /// answers with, so this costs a planning and no execution. The ticket
  /// that comes back carries the query text, which is what makes
  /// `DoGetStatement` able to run it without anything kept here.
  arrow::Result<std::unique_ptr<arrow::flight::FlightInfo>>
  GetFlightInfoStatement(const arrow::flight::ServerCallContext &context,
                         const arrow::flight::sql::StatementQuery &command,
                         const arrow::flight::FlightDescriptor &descriptor) override;

  /// Runs the query the ticket carries and streams the answer.
  arrow::Result<std::unique_ptr<arrow::flight::FlightDataStream>>
  DoGetStatement(const arrow::flight::ServerCallContext &context,
                 const arrow::flight::sql::StatementQueryTicket &command) override;

private:
  struct State;

  explicit FlightSqlService(std::unique_ptr<State> state);

  std::unique_ptr<State> state;
};

} // namespace meldserver

#endif // MELD_SERVER_FLIGHTSQLSERVICE_H
