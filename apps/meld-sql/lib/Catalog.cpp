//===- Catalog.cpp - The tables a query may read ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meldsql/Catalog.h"

#include "meldsql/SqlPlanner.h"

#include "meld/Execution/ArrowTable.h"
#include "meld/Support/Fatal.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/io/file.h>
#include <arrow/ipc/reader.h>
#include <arrow/type.h>
#include <arrow/util/key_value_metadata.h>

using namespace llvm;

namespace {

/// The SQL spelling of an Arrow type, for the `CREATE TABLE` that tells
/// the planner what a table holds.
///
/// Only the types Meld can read are here. One it cannot is better reported
/// as the column it is than as a failure later on, in a plan, about a
/// Substrait type with no counterpart.
Expected<std::string> sqlTypeOf(const arrow::DataType &type) {
  switch (type.id()) {
  case arrow::Type::BOOL:
    return "BOOLEAN";
  case arrow::Type::INT8:
    return "TINYINT";
  case arrow::Type::INT16:
    return "SMALLINT";
  case arrow::Type::INT32:
    return "INTEGER";
  case arrow::Type::INT64:
    return "BIGINT";
  case arrow::Type::FLOAT:
    return "FLOAT";
  case arrow::Type::DOUBLE:
    return "DOUBLE";
  case arrow::Type::DATE32:
    return "DATE";
  case arrow::Type::TIMESTAMP:
    switch (static_cast<const arrow::TimestampType &>(type).unit()) {
    case arrow::TimeUnit::SECOND:
      return "TIMESTAMP_S";
    case arrow::TimeUnit::MILLI:
      return "TIMESTAMP_MS";
    case arrow::TimeUnit::MICRO:
      return "TIMESTAMP";
    case arrow::TimeUnit::NANO:
      return "TIMESTAMP_NS";
    }
    break;
  default:
    break;
  }
  return meldsql::fail("Meld has no type for the Arrow type " + type.ToString());
}

/// The domain a field's codes come from, which a store records in the
/// field's metadata, or nothing when the field holds no codes.
std::string domainOfField(const arrow::Field &field, StringRef path) {
  const std::shared_ptr<const arrow::KeyValueMetadata> &metadata = field.metadata();
  if (!metadata)
    return std::string();
  arrow::Result<std::string> domain = metadata->Get(mlir::meld::dictionaryDomainKey);
  if (!domain.ok())
    return std::string();

  // The codes of a domain are `int32` wherever they are, and the store that
  // wrote the metadata wrote the column, so one that disagrees is a file
  // nothing could have produced.
  if (field.type()->id() != arrow::Type::INT32)
    mlir::meld::fatal(Twine("the column '") + field.name() + "' of " + path +
                      " holds the codes of '" + *domain + "' and is " + field.type()->ToString() +
                      " rather than int32");
  return *domain;
}

/// The columns of an Arrow IPC file, which states its own schema.
Expected<std::vector<meldsql::Column>> columnsOfArrowFile(StringRef path) {
  arrow::Result<std::shared_ptr<arrow::io::ReadableFile>> file =
      arrow::io::ReadableFile::Open(path.str());
  if (!file.ok())
    return meldsql::fail("could not open " + path + ": " + file.status().message());

  arrow::Result<std::shared_ptr<arrow::ipc::RecordBatchFileReader>> reader =
      arrow::ipc::RecordBatchFileReader::Open(*file);
  if (!reader.ok())
    return meldsql::fail("could not read " + path + " as Arrow IPC: " + reader.status().message());

  std::vector<meldsql::Column> columns;
  for (const std::shared_ptr<arrow::Field> &field : (*reader)->schema()->fields()) {
    std::string domain = domainOfField(*field, path);
    if (!domain.empty()) {
      columns.push_back({field->name(), "VARCHAR", std::move(domain)});
      continue;
    }

    Expected<std::string> sqlType = sqlTypeOf(*field->type());
    if (!sqlType)
      return joinErrors(meldsql::fail("the column '" + field->name() + "' of " + path + ": "),
                        sqlType.takeError());
    columns.push_back({field->name(), *sqlType, std::string()});
  }
  return columns;
}

/// The columns of a CSV file, as DuckDB's sniffer reads them.
///
/// The sniffer decides, and Meld is told: the types it reports are the
/// ones the query is planned against, so they are the ones the plan
/// states, and the plan is what Arrow reads the file with. Letting the two
/// infer separately is how they would come to disagree.
Expected<std::vector<meldsql::Column>> columnsOfCsvFile(StringRef path,
                                                        meldsql::SqlPlanner &planner) {
  Expected<std::vector<meldsql::ResultRow>> described =
      planner.query("DESCRIBE SELECT * FROM read_csv(" + meldsql::quoteLiteral(path) + ")");
  if (!described)
    return joinErrors(meldsql::fail("could not read the columns of " + path + ": "),
                      described.takeError());

  std::vector<meldsql::Column> columns;
  for (const meldsql::ResultRow &row : *described) {
    if (row.size() < 2 || !row[0] || !row[1])
      return meldsql::fail("could not read the columns of " + path);
    columns.push_back({*row[0], *row[1], std::string()});
  }
  if (columns.empty())
    return meldsql::fail(path + " has no columns");
  return columns;
}

} // namespace

std::string meldsql::Table::name() const { return join(nameParts, "."); }

StringRef meldsql::Table::domainOf(StringRef column) const {
  auto found = llvm::find_if(columns, [&](const Column &bound) { return bound.name == column; });
  return found == columns.end() ? StringRef() : StringRef(found->domain);
}

Error meldsql::Catalog::bind(StringRef binding) {
  auto [name, path] = binding.split('=');
  if (path.empty() || name.empty())
    return fail("expected --table <name>=<path>, got '" + binding + "'");

  SmallVector<StringRef> parts;
  name.split(parts, '.');
  if (any_of(parts, [](StringRef part) { return part.empty(); }))
    return fail("'" + name + "' is not a table name");

  // DuckDB nests a table in a schema and a schema in a database, and a
  // database beyond the one that is open has to be attached rather than
  // declared. Two parts is as deep as a declaration reaches.
  if (parts.size() > 2)
    return fail("'" + name + "' names a table in " + Twine(parts.size()) +
                " parts; meld-sql understands <table> and <schema>.<table>");

  Table table;
  for (StringRef part : parts)
    table.nameParts.push_back(part.str());
  table.path = path.str();

  if (any_of(tables_, [&](const Table &bound) { return bound.nameParts == table.nameParts; }))
    return fail("'" + name + "' is bound twice");

  tables_.push_back(std::move(table));
  return Error::success();
}

Error meldsql::Catalog::describeIn(SqlPlanner &planner) {
  for (Table &table : tables_) {
    Expected<std::vector<Column>> columns = sys::path::extension(table.path) == ".arrow"
                                                ? columnsOfArrowFile(table.path)
                                                : columnsOfCsvFile(table.path, planner);
    if (!columns)
      return columns.takeError();
    table.columns = std::move(*columns);

    if (table.nameParts.size() == 2) {
      if (Error error = planner.run("CREATE SCHEMA IF NOT EXISTS " +
                                    quoteIdentifier(table.nameParts.front())))
        return error;
    }

    std::string statement;
    raw_string_ostream out(statement);
    out << "CREATE TABLE ";
    interleave(
        table.nameParts, out, [&](const std::string &part) { out << quoteIdentifier(part); }, ".");
    out << "(";
    interleave(
        table.columns, out,
        [&](const Column &column) { out << quoteIdentifier(column.name) << " " << column.sqlType; },
        ", ");
    out << ")";

    if (Error error = planner.run(statement))
      return joinErrors(fail("could not declare the table '" + table.name() + "': "),
                        std::move(error));
  }
  return Error::success();
}

Expected<const meldsql::Table &> meldsql::Catalog::resolve(ArrayRef<std::string> nameParts) const {
  auto isSuffixOf = [&](const Table &table) {
    if (nameParts.size() > table.nameParts.size())
      return false;
    return std::equal(nameParts.rbegin(), nameParts.rend(), table.nameParts.rbegin());
  };

  std::string name = join(nameParts, ".");
  const Table *found = nullptr;
  for (const Table &table : tables_) {
    if (!isSuffixOf(table))
      continue;
    if (found)
      return fail("the plan reads '" + name + "', which names both '" + found->name() + "' and '" +
                  table.name() + "'");
    found = &table;
  }

  if (!found)
    return fail("the plan reads '" + name + "', which no --table binds");
  return *found;
}

const meldsql::Table *meldsql::Catalog::find(StringRef name) const {
  auto found = llvm::find_if(tables_, [&](const Table &table) { return table.name() == name; });
  return found == tables_.end() ? nullptr : &*found;
}
