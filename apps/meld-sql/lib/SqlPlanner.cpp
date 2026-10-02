//===- SqlPlanner.cpp - DuckDB, as a SQL front end -------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meldsql/SqlPlanner.h"

#include "meldsql/Error.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/JSON.h"

#include <duckdb.h>

using namespace llvm;

namespace meldsql {

/// The database and the connection to it, which outlive every result taken
/// from them and are closed in the order they were opened.
struct SqlPlanner::Session {
  duckdb_database database = nullptr;
  duckdb_connection connection = nullptr;

  ~Session() {
    if (connection)
      duckdb_disconnect(&connection);
    if (database)
      duckdb_close(&database);
  }
};

} // namespace meldsql

namespace {

/// A result, destroyed however the function holding it leaves.
class Result {
public:
  ~Result() { duckdb_destroy_result(&result_); }
  Result() = default;
  Result(const Result &) = delete;
  Result &operator=(const Result &) = delete;

  duckdb_result *get() { return &result_; }

  StringRef error() {
    const char *message = duckdb_result_error(&result_);
    return message ? StringRef(message) : StringRef("the query failed without saying why");
  }

private:
  duckdb_result result_{};
};

/// A chunk of a result, destroyed the same way.
class Chunk {
public:
  explicit Chunk(duckdb_data_chunk chunk) : chunk_(chunk) {}
  ~Chunk() {
    if (chunk_)
      duckdb_destroy_data_chunk(&chunk_);
  }
  Chunk(const Chunk &) = delete;
  Chunk &operator=(const Chunk &) = delete;

  explicit operator bool() const { return chunk_ != nullptr; }
  duckdb_data_chunk get() const { return chunk_; }

private:
  duckdb_data_chunk chunk_;
};

/// The characters of a DuckDB string, which is held either inside the
/// value or behind a pointer depending on how long it is.
StringRef stringOf(const duckdb_string_t &value) {
  if (duckdb_string_is_inlined(value))
    return StringRef(value.value.inlined.inlined, value.value.inlined.length);
  return StringRef(value.value.pointer.ptr, value.value.pointer.length);
}

/// Reads one chunk's rows of `columns` columns of text into `rows`.
Error readChunk(duckdb_data_chunk chunk, idx_t columns, std::vector<meldsql::ResultRow> &rows) {
  idx_t count = duckdb_data_chunk_get_size(chunk);
  for (idx_t row = 0; row != count; ++row)
    rows.emplace_back(columns);

  size_t first = rows.size() - count;
  for (idx_t column = 0; column != columns; ++column) {
    duckdb_vector vector = duckdb_data_chunk_get_vector(chunk, column);
    duckdb_logical_type type = duckdb_vector_get_column_type(vector);
    duckdb_type kind = duckdb_get_type_id(type);
    duckdb_destroy_logical_type(&type);
    if (kind != DUCKDB_TYPE_VARCHAR)
      return meldsql::fail("the planner answered with a column that is not text");

    auto *values = static_cast<duckdb_string_t *>(duckdb_vector_get_data(vector));
    uint64_t *validity = duckdb_vector_get_validity(vector);
    for (idx_t row = 0; row != count; ++row) {
      if (validity && !duckdb_validity_row_is_valid(validity, row))
        continue;
      rows[first + row][column] = stringOf(values[row]).str();
    }
  }
  return Error::success();
}

} // namespace

//===----------------------------------------------------------------------===//
// Quoting
//===----------------------------------------------------------------------===//

std::string meldsql::quoteLiteral(StringRef text) {
  std::string quoted = "'";
  for (char character : text) {
    if (character == '\'')
      quoted += '\'';
    quoted += character;
  }
  quoted += '\'';
  return quoted;
}

std::string meldsql::quoteIdentifier(StringRef name) {
  std::string quoted = "\"";
  for (char character : name) {
    if (character == '"')
      quoted += '"';
    quoted += character;
  }
  quoted += '"';
  return quoted;
}

//===----------------------------------------------------------------------===//
// Opening
//===----------------------------------------------------------------------===//

meldsql::SqlPlanner::SqlPlanner(std::unique_ptr<Session> session) : session_(std::move(session)) {}

meldsql::SqlPlanner::~SqlPlanner() = default;

Expected<std::unique_ptr<meldsql::SqlPlanner>> meldsql::SqlPlanner::open(StringRef extensionPath) {
  auto session = std::make_unique<Session>();

  char *message = nullptr;
  if (duckdb_open_ext(nullptr, &session->database, nullptr, &message) == DuckDBError) {
    std::string reason = message ? message : "no reason given";
    duckdb_free(message);
    return fail("could not open DuckDB: " + reason);
  }
  if (duckdb_connect(session->database, &session->connection) == DuckDBError)
    return fail("could not connect to DuckDB");

  std::unique_ptr<SqlPlanner> planner(new SqlPlanner(std::move(session)));

  // The Substrait producer is an extension rather than part of DuckDB, so
  // it has to be there before a plan can be asked for. Installing it is a
  // download the first time and a cache hit afterwards; a build or a
  // machine that cannot reach the network says where to find the file
  // instead.
  auto because = [](const Twine &what, Error error) {
    return fail(what + ": " + toString(std::move(error)));
  };

  if (!extensionPath.empty()) {
    if (Error error = planner->run("LOAD " + quoteLiteral(extensionPath)))
      return because("could not load the Substrait extension from " + extensionPath,
                     std::move(error));
    return planner;
  }

  if (Error error = planner->run("INSTALL substrait FROM community"))
    return because("could not install DuckDB's Substrait extension, which meld-sql needs "
                   "to get a plan out of a query. It is downloaded once and cached; on a "
                   "machine with no network, fetch it elsewhere and pass "
                   "--substrait-extension=<path>. DuckDB said",
                   std::move(error));
  if (Error error = planner->run("LOAD substrait"))
    return because("could not load DuckDB's Substrait extension", std::move(error));
  return planner;
}

//===----------------------------------------------------------------------===//
// Running
//===----------------------------------------------------------------------===//

Error meldsql::SqlPlanner::run(const Twine &sql) {
  SmallString<256> buffer;
  Result result;
  if (duckdb_query(session_->connection, sql.toNullTerminatedStringRef(buffer).data(),
                   result.get()) == DuckDBError)
    return fail(result.error());
  return Error::success();
}

Expected<std::vector<meldsql::ResultRow>> meldsql::SqlPlanner::query(const Twine &sql) {
  SmallString<256> buffer;
  Result result;
  if (duckdb_query(session_->connection, sql.toNullTerminatedStringRef(buffer).data(),
                   result.get()) == DuckDBError)
    return fail(result.error());

  idx_t columns = duckdb_column_count(result.get());
  std::vector<ResultRow> rows;
  while (Chunk chunk{duckdb_fetch_chunk(*result.get())}) {
    if (Error error = readChunk(chunk.get(), columns, rows))
      return std::move(error);
  }
  return rows;
}

//===----------------------------------------------------------------------===//
// Clauses that do not survive the plan
//===----------------------------------------------------------------------===//

namespace {

/// Whether any function call in a parsed query has a `FILTER` clause.
bool hasFilteredCall(const json::Value &node) {
  if (const json::Array *items = node.getAsArray())
    return any_of(*items, hasFilteredCall);

  const json::Object *object = node.getAsObject();
  if (!object)
    return false;

  if (object->getString("class") == "FUNCTION")
    if (const json::Value *filter = object->get("filter"))
      if (filter->kind() != json::Value::Null)
        return true;

  return any_of(*object, [](const auto &entry) { return hasFilteredCall(entry.second); });
}

} // namespace

Error meldsql::SqlPlanner::rejectDroppedClauses(StringRef sql) {
  // The parse is DuckDB's own, so this reads the query the way the planner
  // about to plan it does rather than the way a search through the text
  // would. A query DuckDB cannot parse is not turned down here: asking for
  // the plan is next, and that is where it belongs.
  Expected<std::vector<ResultRow>> rows =
      query("SELECT json_serialize_sql(" + quoteLiteral(sql) + ")");
  if (!rows)
    return rows.takeError();
  if (rows->size() != 1 || rows->front().size() != 1 || !rows->front().front())
    return Error::success();

  Expected<json::Value> parsed = json::parse(*rows->front().front());
  if (!parsed)
    return parsed.takeError();

  if (hasFilteredCall(*parsed))
    return fail("DuckDB's Substrait producer leaves a FILTER clause out of the plan rather "
                "than refusing to write one, so the aggregate would run over every row and "
                "quietly answer the wrong question. Write the condition inside the "
                "aggregate instead, as sum(CASE WHEN <condition> THEN <value> END), which "
                "means the same thing because an aggregate skips NULL");
  return Error::success();
}

Expected<std::string> meldsql::SqlPlanner::substraitFor(StringRef sql, bool optimize) {
  if (Error error = rejectDroppedClauses(sql))
    return std::move(error);

  Expected<std::vector<ResultRow>> rows =
      query("CALL get_substrait_json(" + quoteLiteral(sql) +
            ", enable_optimizer := " + (optimize ? "true" : "false") + ")");
  if (!rows)
    return rows.takeError();

  if (rows->size() != 1 || rows->front().size() != 1 || !rows->front().front())
    return fail("the planner did not answer with a plan");
  return *rows->front().front();
}
