//===- SqlPlanner.h - DuckDB, as a SQL front end ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Where the SQL goes. DuckDB parses the query, resolves its names against
// the tables it has been told about, works out the types, and hands back a
// Substrait plan. No data is ever put into it: the tables it holds are
// empty declarations, and the rows stay in the files Meld reads them from.
//
// Only DuckDB's C API is used, which is the one it keeps stable, and it is
// confined to the implementation — nothing in this header names it. So the
// rest of the application knows there is a planner and does not know what
// it is.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_SQL_SQLPLANNER_H
#define MELD_SQL_SQLPLANNER_H

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"

#include <memory>
#include <string>
#include <vector>

namespace meldsql {

/// A row of a result, one string per column. NULL reads as nothing.
using ResultRow = std::vector<std::optional<std::string>>;

class SqlPlanner {
public:
  /// Opens an in-memory database and loads the Substrait extension.
  ///
  /// `extensionPath` names an extension file to load; when it is empty the
  /// extension is installed from DuckDB's community repository, which
  /// needs the network the first time and is cached afterwards.
  static llvm::Expected<std::unique_ptr<SqlPlanner>> open(llvm::StringRef extensionPath);

  ~SqlPlanner();
  SqlPlanner(const SqlPlanner &) = delete;
  SqlPlanner &operator=(const SqlPlanner &) = delete;

  /// Runs `sql` for its effect.
  llvm::Error run(const llvm::Twine &sql);

  /// Runs `sql` and reads every column of every row back as text.
  llvm::Expected<std::vector<ResultRow>> query(const llvm::Twine &sql);

  /// The Substrait plan for `sql`, as the JSON encoding of the protobuf.
  ///
  /// `optimize` lets DuckDB's optimizer rewrite the plan first. It is off
  /// by default, and should stay off while the tables are empty
  /// declarations: an optimizer that believes a table has no rows is
  /// entitled to replace the scan of it with nothing, and does.
  llvm::Expected<std::string> substraitFor(llvm::StringRef sql, bool optimize);

private:
  struct Session;

  explicit SqlPlanner(std::unique_ptr<Session> session);

  /// An error if `sql` is written with a clause the Substrait producer
  /// leaves out of the plan.
  ///
  /// The plan is otherwise the whole of what this program knows about the
  /// query, so a clause that does not reach it is one that silently did not
  /// happen. There is no way to see the omission in the plan — the clause
  /// is simply not there — so the query itself is read, by asking DuckDB
  /// for the parse of it.
  llvm::Error rejectDroppedClauses(llvm::StringRef sql);

  std::unique_ptr<Session> session_;
};

/// `text` as a SQL string literal, quotes included.
std::string quoteLiteral(llvm::StringRef text);

/// `name` as a SQL identifier, quotes included.
std::string quoteIdentifier(llvm::StringRef name);

} // namespace meldsql

#endif // MELD_SQL_SQLPLANNER_H
