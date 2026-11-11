//===- meld-velox-run.cpp - Running a plan the way a host does --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Loads libmeld-velox at run time, as a host does, and runs a plan through
// nothing but its C interface: the table goes over as batches of the Arrow
// C data interface and the answer comes back the same way.
//
// Like a host, this has none of Meld, MLIR or LLVM linked into it. What it
// reads the table as is what the library says the plan reads.
//
//===----------------------------------------------------------------------===//

#include "meldvelox/MeldVelox.h"

#include <arrow/api.h>
#include <arrow/c/bridge.h>
#include <arrow/csv/api.h>
#include <arrow/io/api.h>

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Arguments {
  std::string plan;
  std::string library;
  std::string table;
  int64_t batchRows = 1024;
  uint32_t jobs = 1;
  uint32_t target = MELD_VELOX_TARGET_CPU;
  int repeat = 1;
  bool checkOnly = false;
  bool renameColumns = false;
  bool byRow = false;
};

const char *usage = "usage: meld-velox-run <plan> --library <path> --table <path>\n"
                    "         [--batch-rows <n>] [--jobs <n>] [--target cpu|gpu|cudf]\n"
                    "         [--repeat <n>] [--check] [--rename-columns] [--rows]\n";

bool parse(int argc, char **argv, Arguments &arguments) {
  for (int index = 1; index < argc; ++index) {
    std::string argument = argv[index];
    auto value = [&]() -> const char * { return index + 1 < argc ? argv[++index] : nullptr; };
    const char *next = nullptr;
    if (argument == "--library" && (next = value()))
      arguments.library = next;
    else if (argument == "--table" && (next = value()))
      arguments.table = next;
    else if (argument == "--batch-rows" && (next = value()))
      arguments.batchRows = std::atoll(next);
    else if (argument == "--jobs" && (next = value()))
      arguments.jobs = static_cast<uint32_t>(std::atoi(next));
    else if (argument == "--target" && (next = value())) {
      std::string_view name = next;
      if (name == "cpu")
        arguments.target = MELD_VELOX_TARGET_CPU;
      else if (name == "gpu")
        arguments.target = MELD_VELOX_TARGET_GPU;
      else if (name == "cudf")
        arguments.target = MELD_VELOX_TARGET_CUDF;
      else
        return false;
    } else if (argument == "--repeat" && (next = value()))
      arguments.repeat = std::atoi(next);
    else if (argument == "--check")
      arguments.checkOnly = true;
    else if (argument == "--rename-columns")
      arguments.renameColumns = true;
    else if (argument == "--rows")
      arguments.byRow = true;
    else if (!argument.starts_with("--") && arguments.plan.empty())
      arguments.plan = argument;
    else
      return false;
  }
  return !arguments.plan.empty() && !arguments.library.empty() && !arguments.table.empty() &&
         arguments.batchRows > 0 && arguments.repeat > 0;
}

int failWith(const std::string &message) {
  std::cerr << "meld-velox-run: " << message << "\n";
  return 1;
}

double millisecondsSince(std::chrono::steady_clock::time_point started) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
      .count();
}

struct Library {
  decltype(&meld_velox_abi_version) abiVersion;
  decltype(&meld_velox_input_schema) inputSchema;
  decltype(&meld_velox_check) check;
  decltype(&meld_velox_run) run;
  decltype(&meld_velox_free) release;

  int failWith(char *error) const {
    std::cerr << "meld-velox-run: " << error << "\n";
    release(error);
    return 1;
  }
};

template <typename Fn> void resolve(void *handle, const char *name, Fn &fn) {
  fn = reinterpret_cast<Fn>(dlsym(handle, name));
}

std::vector<std::string> headerOf(const std::string &path) {
  std::ifstream file(path);
  std::string line;
  std::getline(file, line);
  std::vector<std::string> names;
  std::stringstream fields(line);
  for (std::string name; std::getline(fields, name, ',');)
    names.push_back(name);
  return names;
}

/// The table at `path`, read as the columns of `schema`, in its order and at
/// its types. The file's columns are the plan's by name where the file has
/// every name the plan reads, as a file written for one of Meld's own plans
/// does; otherwise they are the plan's by place, as a host's are.
arrow::Result<std::shared_ptr<arrow::Table>> readCsv(const std::string &path,
                                                     const std::shared_ptr<arrow::Schema> &schema) {
  auto header = headerOf(path);
  bool byName =
      std::all_of(schema->fields().begin(), schema->fields().end(),
                  [&](const std::shared_ptr<arrow::Field> &field) {
                    return std::find(header.begin(), header.end(), field->name()) != header.end();
                  });
  if (!byName && header.size() < static_cast<size_t>(schema->num_fields()))
    return arrow::Status::Invalid("the plan reads ", schema->num_fields(), " columns and ", path,
                                  " has ", header.size());

  arrow::csv::ConvertOptions convert = arrow::csv::ConvertOptions::Defaults();
  for (int field = 0; field < schema->num_fields(); ++field) {
    const std::string &column = byName ? schema->field(field)->name() : header[field];
    convert.column_types[column] = schema->field(field)->type();
    convert.include_columns.push_back(column);
  }

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::io::ReadableFile> file,
                        arrow::io::ReadableFile::Open(path));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::csv::TableReader> reader,
                        arrow::csv::TableReader::Make(arrow::io::default_io_context(), file,
                                                      arrow::csv::ReadOptions::Defaults(),
                                                      arrow::csv::ParseOptions::Defaults(),
                                                      convert));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> table, reader->Read());
  // A plan that reads no columns still reads the rows, as COUNT(*) does,
  // and an empty list of columns to include asks for all of them.
  if (schema->num_fields() == 0)
    return table->SelectColumns({});
  return table->RenameColumns(schema->field_names());
}

/// One line per row, its values separated by commas, so that a test can
/// check the rows as a set.
arrow::Status printRows(const arrow::RecordBatch &batch) {
  for (int64_t row = 0; row < batch.num_rows(); ++row) {
    for (int column = 0; column < batch.num_columns(); ++column) {
      ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Scalar> value,
                            batch.column(column)->GetScalar(row));
      std::cout << (column ? ", " : "") << value->ToString();
    }
    std::cout << "\n";
  }
  return arrow::Status::OK();
}

} // namespace

int main(int argc, char **argv) {
  Arguments arguments;
  if (!parse(argc, argv, arguments)) {
    std::cerr << usage;
    return 2;
  }

  std::ifstream planFile(arguments.plan);
  if (!planFile)
    return failWith("cannot read " + arguments.plan);
  std::string plan((std::istreambuf_iterator<char>(planFile)), std::istreambuf_iterator<char>());

  void *handle = dlopen(arguments.library.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle)
    return failWith("cannot load " + arguments.library + ": " + dlerror());

  Library library;
  resolve(handle, "meld_velox_abi_version", library.abiVersion);
  resolve(handle, "meld_velox_input_schema", library.inputSchema);
  resolve(handle, "meld_velox_check", library.check);
  resolve(handle, "meld_velox_run", library.run);
  resolve(handle, "meld_velox_free", library.release);
  if (!library.abiVersion || !library.inputSchema || !library.check || !library.run ||
      !library.release)
    return failWith("the library does not export the C interface");
  if (library.abiVersion() != MELD_VELOX_ABI_VERSION)
    return failWith("the library speaks version " + std::to_string(library.abiVersion()) +
                    " of the interface and this speaks " + std::to_string(MELD_VELOX_ABI_VERSION));

  MeldVeloxOptions options{arguments.jobs, arguments.target};
  char *error = nullptr;
  ArrowSchema checkedSchema;
  auto started = std::chrono::steady_clock::now();
  if (library.check(plan.data(), plan.size(), &options, &checkedSchema, &error))
    return library.failWith(error);
  if (arguments.repeat > 1)
    std::cerr << "check: " << millisecondsSince(started) << " ms\n";
  auto answers = arrow::ImportSchema(&checkedSchema);
  if (!answers.ok())
    return failWith("cannot read what the plan answers: " + answers.status().ToString());
  if (arguments.checkOnly) {
    std::cout << "the plan can run, answering\n" << (*answers)->ToString() << "\n";
    return 0;
  }

  ArrowSchema planSchema;
  if (library.inputSchema(plan.data(), plan.size(), &planSchema, &error))
    return library.failWith(error);
  auto reads = arrow::ImportSchema(&planSchema);
  if (!reads.ok())
    return failWith("cannot read what the plan reads: " + reads.status().ToString());

  auto table = readCsv(arguments.table, *reads);
  if (!table.ok())
    return failWith("cannot read " + arguments.table + ": " + table.status().ToString());

  auto sentSchema = (*table)->schema();
  if (arguments.renameColumns) {
    std::vector<std::string> names;
    for (int field = 0; field < sentSchema->num_fields(); ++field)
      names.push_back("c" + std::to_string(field));
    sentSchema = *sentSchema->WithNames(names);
  }

  // What a run is handed it releases, so every run is handed its own.
  arrow::TableBatchReader reader(**table);
  reader.set_chunksize(arguments.batchRows);
  std::vector<std::shared_ptr<arrow::RecordBatch>> rows;
  std::shared_ptr<arrow::RecordBatch> batch;
  while (reader.ReadNext(&batch).ok() && batch)
    rows.push_back(*batch->ReplaceSchema(sentSchema));

  std::shared_ptr<arrow::RecordBatch> answered;
  for (int call = 0; call < arguments.repeat; ++call) {
    std::vector<ArrowArray> batches(rows.size());
    for (size_t index = 0; index < rows.size(); ++index)
      if (arrow::Status status = arrow::ExportRecordBatch(*rows[index], &batches[index]);
          !status.ok())
        return failWith("cannot export a batch: " + status.ToString());

    ArrowSchema schema;
    if (arrow::Status status = arrow::ExportSchema(*sentSchema, &schema); !status.ok())
      return failWith("cannot export the schema: " + status.ToString());

    ArrowSchema answerSchema;
    ArrowArray answer;
    started = std::chrono::steady_clock::now();
    if (library.run(plan.data(), plan.size(), &options, &schema, batches.data(), batches.size(),
                    &answerSchema, &answer, &error))
      return library.failWith(error);
    if (arguments.repeat > 1)
      std::cerr << "run " << call << ": " << millisecondsSince(started) << " ms\n";

    auto imported = arrow::ImportRecordBatch(&answer, &answerSchema);
    if (!imported.ok())
      return failWith("cannot read the answer: " + imported.status().ToString());
    answered = *imported;
  }
  std::cout << answered->schema()->ToString() << "\n";
  if (!arguments.byRow) {
    std::cout << answered->ToString() << "\n";
    return 0;
  }
  if (arrow::Status status = printRows(*answered); !status.ok())
    return failWith("cannot print the answer: " + status.ToString());
  return 0;
}
