//===- MeldVelox.cpp - Meld behind the Arrow C data interface ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meldvelox/MeldVelox.h"

#include "meld-builtin/Builtin.h"

#include "meld/Config.h"
#include "meld/Execution/Dictionary.h"
#include "meld/Execution/JitEngine.h"
#include "meld/Execution/PtxCompiler.h"
#include "meld/Execution/RunPlan.h"
#include "meld/Execution/Target.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>
#include <arrow/c/bridge.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

using namespace mlir;
using namespace mlir::meld;

namespace {

void registerOnce() {
  static std::once_flag registered;
  std::call_once(registered, [] {
    registerBuiltinLowering();
    registerBuiltinExecution();
  });
}

char *copyOf(const std::string &message) {
  char *copy = static_cast<char *>(std::malloc(message.size() + 1));
  std::memcpy(copy, message.c_str(), message.size() + 1);
  return copy;
}

/// What one call needs of MLIR, and what MLIR said while it was needed.
///
/// A context of its own per call, because the host calls from as many
/// threads as it runs drivers on and a context is not to be shared between
/// them. It runs no threads of its own: the host already has them all busy.
class Session {
public:
  Session() : context(makeRegistry(), MLIRContext::Threading::DISABLED) {
    handler.emplace(&context, [this](Diagnostic &diagnostic) {
      if (!diagnostics.empty())
        diagnostics += "\n";
      diagnostics += diagnostic.str();
      for (const Diagnostic &note : diagnostic.getNotes())
        diagnostics += "\n  note: " + note.str();
      return success();
    });
  }

  MLIRContext context;
  std::string diagnostics;

  int fail(const llvm::Twine &what, char **error) const {
    std::string message = what.str();
    if (!diagnostics.empty())
      message += ": " + diagnostics;
    if (error)
      *error = copyOf(message);
    return 1;
  }

private:
  static DialectRegistry makeRegistry() {
    DialectRegistry registry;
    registerJitDialects(registry);
#if MELD_ENABLE_NVPTX
    registerPtxDialects(registry);
#endif
    return registry;
  }

  std::optional<ScopedDiagnosticHandler> handler;
};

/// A plan the host can run: one root, which reads one table.
struct Bound {
  OwningOpRef<ModuleOp> module;
  PlanInputs inputs;
  TableInput table;
};

FailureOr<Bound> bind(Session &session, const char *plan, size_t length) {
  Bound bound;
  bound.module = parseSourceString<ModuleOp>(llvm::StringRef(plan, length), &session.context);
  if (!bound.module)
    return failure();

  FailureOr<PlanInputs> inputs = planInputs(*bound.module);
  if (failed(inputs))
    return failure();

  FailureOr<std::vector<TableInput>> tables = tablesToBind(*inputs, bound.module->getLoc());
  if (failed(tables))
    return failure();

  if (inputs->size() != 1 || tables->size() != 1) {
    bound.module->emitError() << "a plan run for a host has one root reading one table; this "
                                 "one has "
                              << inputs->size() << " roots reading " << tables->size() << " tables";
    return failure();
  }

  bound.inputs = std::move(*inputs);
  bound.table = std::move(tables->front());
  return bound;
}

FailureOr<RunOptions> runOptionsOf(const MeldVeloxOptions *options) {
  RunOptions run;
  run.threads = options && options->threads ? options->threads : 1;
  uint32_t target = options ? options->target : uint32_t{MELD_VELOX_TARGET_CPU};
  switch (target) {
  case MELD_VELOX_TARGET_CPU:
    run.target = Target::Cpu;
    break;
  case MELD_VELOX_TARGET_GPU:
    run.target = Target::Gpu;
    break;
  case MELD_VELOX_TARGET_CUDF:
    run.target = Target::Cudf;
    break;
  default:
    return failure();
  }

  // A column the cache kept would keep the host's buffers alive after the
  // host has let them go, and an engine that accounts for its memory by the
  // query treats that as a leak.
  run.hostFragmentCacheBytes = 0;
  run.deviceFragmentCacheBytes = 0;
  return run;
}

void releaseAll(ArrowSchema *schema, ArrowArray *batches, size_t count) {
  if (schema && schema->release)
    schema->release(schema);
  for (size_t index = 0; index < count; ++index)
    if (batches[index].release)
      batches[index].release(&batches[index]);
}

/// The table `bound` reads, out of the host's batches. The plan's schema
/// names the columns and states their types; the host's says what it sent,
/// and has to agree with it on every type but on no name.
arrow::Result<std::shared_ptr<arrow::Table>>
importTable(const std::shared_ptr<arrow::Schema> &expected, ArrowSchema *schema,
            ArrowArray *batches, size_t count) {
  // Imported first, so that whatever fails after it, each batch is released
  // by what it was imported into rather than by hand.
  arrow::Result<std::shared_ptr<arrow::Schema>> sent = arrow::ImportSchema(schema);
  if (!sent.ok()) {
    releaseAll(nullptr, batches, count);
    return sent.status();
  }

  std::vector<std::shared_ptr<arrow::RecordBatch>> imported;
  imported.reserve(count);
  arrow::Status status;
  for (size_t index = 0; index < count; ++index) {
    if (!status.ok()) {
      batches[index].release(&batches[index]);
      continue;
    }
    arrow::Result<std::shared_ptr<arrow::RecordBatch>> batch =
        arrow::ImportRecordBatch(&batches[index], *sent);
    if (batch.ok())
      imported.push_back(std::move(*batch));
    else
      status = batch.status();
  }
  ARROW_RETURN_NOT_OK(status);

  if ((*sent)->num_fields() != expected->num_fields())
    return arrow::Status::Invalid("the plan reads ", expected->num_fields(),
                                  " columns and was sent ", (*sent)->num_fields());

  // Counted from the batches, since a plan that reads no columns, as
  // COUNT(*) does, has no column to count them from.
  int64_t rows = 0;
  for (const std::shared_ptr<arrow::RecordBatch> &batch : imported)
    rows += batch->num_rows();

  std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
  for (int field = 0; field < expected->num_fields(); ++field) {
    const std::shared_ptr<arrow::DataType> &wanted = expected->field(field)->type();
    const std::shared_ptr<arrow::DataType> &got = (*sent)->field(field)->type();
    if (!wanted->Equals(*got))
      return arrow::Status::TypeError("column ", field, " ('", expected->field(field)->name(),
                                      "') is read as ", wanted->ToString(), " and was sent as ",
                                      got->ToString());

    arrow::ArrayVector chunks;
    chunks.reserve(imported.size());
    for (const std::shared_ptr<arrow::RecordBatch> &batch : imported)
      chunks.push_back(batch->column(field));
    columns.push_back(std::make_shared<arrow::ChunkedArray>(std::move(chunks), wanted));
  }
  return arrow::Table::Make(expected, std::move(columns), rows);
}

arrow::Status exportAnswer(const std::shared_ptr<arrow::Table> &table, ArrowSchema *schema,
                           ArrowArray *array) {
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::RecordBatch> batch, table->CombineChunksToBatch());
  ArrowSchema exportedSchema;
  ARROW_RETURN_NOT_OK(arrow::ExportSchema(*batch->schema(), &exportedSchema));
  if (arrow::Status status = arrow::ExportRecordBatch(*batch, array); !status.ok()) {
    exportedSchema.release(&exportedSchema);
    return status;
  }
  *schema = exportedSchema;
  return arrow::Status::OK();
}

} // namespace

extern "C" {

uint32_t meld_velox_abi_version(void) { return MELD_VELOX_ABI_VERSION; }

int meld_velox_input_schema(const char *plan, size_t plan_length, ArrowSchema *schema,
                            char **error) {
  registerOnce();
  Session session;
  FailureOr<Bound> bound = bind(session, plan, plan_length);
  if (failed(bound))
    return session.fail("Meld cannot read the plan", error);

  if (arrow::Status status = arrow::ExportSchema(*bound->table.schema, schema); !status.ok())
    return session.fail("Meld cannot describe what the plan reads: " + status.ToString(), error);
  return 0;
}

int meld_velox_check(const char *plan, size_t plan_length, const MeldVeloxOptions *options,
                     ArrowSchema *answer_schema, char **error) {
  registerOnce();
  Session session;
  FailureOr<RunOptions> run = runOptionsOf(options);
  if (failed(run))
    return session.fail("Meld has no target " + std::to_string(options->target), error);
  FailureOr<Bound> bound = bind(session, plan, plan_length);
  if (failed(bound))
    return session.fail("Meld cannot read the plan", error);

  arrow::Result<std::shared_ptr<arrow::Table>> empty = arrow::Table::MakeEmpty(bound->table.schema);
  if (!empty.ok())
    return session.fail("Meld cannot make an empty table: " + empty.status().ToString(), error);

  llvm::StringMap<std::shared_ptr<arrow::Table>> tables;
  tables[bound->table.tableName] = *empty;
  FailureOr<std::vector<std::shared_ptr<arrow::Table>>> answers =
      runPlan(*bound->module, bound->inputs, tables, DictionaryMap(), *run);
  if (failed(answers))
    return session.fail("Meld cannot run the plan", error);

  if (answer_schema) {
    if (arrow::Status status = arrow::ExportSchema(*answers->front()->schema(), answer_schema);
        !status.ok())
      return session.fail("Meld cannot describe the plan's answer: " + status.ToString(), error);
  }
  return 0;
}

int meld_velox_run(const char *plan, size_t plan_length, const MeldVeloxOptions *options,
                   ArrowSchema *schema, ArrowArray *batches, size_t count,
                   ArrowSchema *answer_schema, ArrowArray *answer, char **error) {
  registerOnce();
  Session session;
  FailureOr<RunOptions> run = runOptionsOf(options);
  if (failed(run)) {
    releaseAll(schema, batches, count);
    return session.fail("Meld has no target " + std::to_string(options->target), error);
  }
  FailureOr<Bound> bound = bind(session, plan, plan_length);
  if (failed(bound)) {
    releaseAll(schema, batches, count);
    return session.fail("Meld cannot read the plan", error);
  }

  arrow::Result<std::shared_ptr<arrow::Table>> table =
      importTable(bound->table.schema, schema, batches, count);
  if (!table.ok())
    return session.fail("Meld cannot read the rows it was sent: " + table.status().ToString(),
                        error);

  llvm::StringMap<std::shared_ptr<arrow::Table>> tables;
  tables[bound->table.tableName] = *table;
  FailureOr<std::vector<std::shared_ptr<arrow::Table>>> answers =
      runPlan(*bound->module, bound->inputs, tables, DictionaryMap(), *run);
  if (failed(answers))
    return session.fail("Meld could not run the plan", error);

  if (arrow::Status status = exportAnswer(answers->front(), answer_schema, answer); !status.ok())
    return session.fail("Meld cannot hand back its answer: " + status.ToString(), error);
  return 0;
}

void meld_velox_free(char *error) { std::free(error); }

} // extern "C"
