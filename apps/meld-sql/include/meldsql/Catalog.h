//===- Catalog.h - The tables a query may read -----------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Meld has no catalog: a plan states the name and the type of every column
// it reads, and the caller supplies a table for each name. So this is the
// catalog, and it is as small as that leaves it — a name, a file, and the
// columns the file turns out to have.
//
// The columns are discovered once and told to the planner, which is the
// only thing that needs them: it is the planner that resolves `l_discount`
// to a column and decides it is a `DOUBLE`. What comes back states those
// types again, in Substrait, and that is what the plan Meld runs is built
// from. Nothing here is consulted twice.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_SQL_CATALOG_H
#define MELD_SQL_CATALOG_H

#include "meldsql/Error.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <string>
#include <vector>

namespace meldsql {

class SqlPlanner;

/// A column of a table, and the SQL type the planner should bind it at.
struct Column {
  std::string name;
  std::string sqlType;
  /// The domain the column's codes come from, empty unless it holds codes.
  std::string domain;
};

/// A table a query may read, and the file its rows come from.
struct Table {
  /// The name in parts, as the binding spelled it: `tpch.lineitem` is
  /// `{"tpch", "lineitem"}`. A plan names a table this way, and Meld binds
  /// one by the parts joined with dots.
  std::vector<std::string> nameParts;

  /// The file the rows are in, which Meld reads and the planner does not.
  std::string path;

  /// What the file turned out to hold, discovered by `describeIn`.
  std::vector<Column> columns;

  /// The dotted name, which is what Meld binds a table by.
  std::string name() const;

  /// The domain `column` holds the codes of, empty when it holds none.
  llvm::StringRef domainOf(llvm::StringRef column) const;
};

class Catalog {
public:
  /// Binds a table to a file, from a `<name>=<path>` argument.
  llvm::Error bind(llvm::StringRef binding);

  /// Reads the schema of every bound file and declares the tables in
  /// `planner`, so that it can resolve the names a query uses.
  llvm::Error describeIn(SqlPlanner &planner);

  /// The table a plan's `NamedTable` names.
  ///
  /// A plan may name a table by fewer parts than the binding did, because
  /// a producer is free to drop the qualification it resolved the name
  /// with — DuckDB writes `tpch.lineitem` back as `lineitem`. So a name
  /// matches a binding whose parts it is a suffix of, and matching more
  /// than one binding is an error rather than a guess.
  llvm::Expected<const Table &> resolve(llvm::ArrayRef<std::string> nameParts) const;

  /// The table bound under the whole dotted name `name`, which is what a
  /// plan that has been through the import reports reading.
  const Table *find(llvm::StringRef name) const;

  llvm::ArrayRef<Table> tables() const { return tables_; }
  bool empty() const { return tables_.empty(); }

private:
  std::vector<Table> tables_;
};

} // namespace meldsql

#endif // MELD_SQL_CATALOG_H
