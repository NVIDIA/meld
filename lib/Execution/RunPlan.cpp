//===- RunPlan.cpp - Running a plan over Arrow tables -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/RunPlan.h"

#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/JitEngine.h"

#include "mlir/IR/Diagnostics.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ThreadPool.h"

#include <arrow/api.h>

#include <future>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// The dotted name a scan is known by.
std::string tableName(NamedTableOp scanOp) {
  std::string name;
  llvm::raw_string_ostream stream(name);
  llvm::interleave(
      scanOp.getTable().getAsValueRange<StringAttr>(), stream,
      [&](StringRef part) { stream << part; }, ".");
  return name;
}

/// The scan a root reads, or null if it reads none. The pipeline has already
/// been checked by the lowering; this only has to find the bottom of it.
NamedTableOp scanOf(RootOp rootOp) {
  NamedTableOp found;
  rootOp.walk([&](NamedTableOp scanOp) { found = scanOp; });
  return found;
}

/// Whether Arrow stores a field's values as a bitmap rather than as an array
/// of elements. Matches the lowering's own reading of the same type.
bool isBitPacked(const arrow::DataType &type) { return type.id() == arrow::Type::BOOL; }

/// The buffers of one column, as an execution unit reads or writes them.
struct ColumnBuffers {
  void *values = nullptr;
  void *validity = nullptr;
};

/// An input array's buffers. Arrow's own offset is not passed on, so an
/// array that does not start at row zero is copied into one that does; that
/// is rare, and the alternative is a shift in every generated load.
arrow::Result<ColumnBuffers> inputBuffers(std::shared_ptr<arrow::Array> &array) {
  if (array->offset() != 0) {
    ARROW_ASSIGN_OR_RAISE(array, arrow::Concatenate({array}));
  }

  const arrow::ArrayData &data = *array->data();
  ColumnBuffers buffers;
  if (data.buffers.size() > 1 && data.buffers[1])
    buffers.values = const_cast<void *>(static_cast<const void *>(data.buffers[1]->data()));
  // Arrow leaves the validity bitmap out when nothing is NULL, and a unit
  // reads the absence as exactly that.
  if (!data.buffers.empty() && data.buffers[0])
    buffers.validity = const_cast<void *>(static_cast<const void *>(data.buffers[0]->data()));
  return buffers;
}

/// Room for `rows` rows of `field`. Bitmaps are zeroed because a unit only
/// ever sets bits in them, and a validity bitmap of zeroes reads as every
/// row NULL, which is what an unwritten row is.
arrow::Result<std::shared_ptr<arrow::ArrayData>> allocateOutput(const arrow::Field &field,
                                                                int64_t rows) {
  std::shared_ptr<arrow::Buffer> values;
  if (isBitPacked(*field.type())) {
    ARROW_ASSIGN_OR_RAISE(values, arrow::AllocateEmptyBitmap(rows));
  } else {
    const auto &fixedWidth = static_cast<const arrow::FixedWidthType &>(*field.type());
    ARROW_ASSIGN_OR_RAISE(values, arrow::AllocateBuffer(arrow::bit_util::BytesForBits(
                                      static_cast<int64_t>(fixedWidth.bit_width()) * rows)));
  }

  std::shared_ptr<arrow::Buffer> validity;
  if (field.nullable()) {
    ARROW_ASSIGN_OR_RAISE(validity, arrow::AllocateEmptyBitmap(rows));
  }

  return arrow::ArrayData::Make(field.type(), rows, {std::move(validity), std::move(values)});
}

ColumnBuffers outputBuffers(const arrow::ArrayData &data) {
  ColumnBuffers buffers;
  buffers.values = const_cast<void *>(static_cast<const void *>(data.buffers[1]->data()));
  if (data.buffers[0])
    buffers.validity = const_cast<void *>(static_cast<const void *>(data.buffers[0]->data()));
  return buffers;
}

SmallVector<void *> flatten(ArrayRef<ColumnBuffers> columns) {
  SmallVector<void *> flat;
  flat.reserve(columns.size() * ExecutionUnitABI::pointersPerColumn);
  for (const ColumnBuffers &column : columns) {
    flat.push_back(column.values);
    flat.push_back(column.validity);
  }
  return flat;
}

/// Runs `unit` over one chunk and returns the rows it produced.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
runChunk(ExecutionUnitFn unit, const arrow::RecordBatch &chunk,
         const std::shared_ptr<arrow::Schema> &outputSchema) {
  int64_t rows = chunk.num_rows();

  // The arrays are held on to as well as their pointers, because compacting
  // a sliced array produces a new one that has to outlive the call.
  std::vector<std::shared_ptr<arrow::Array>> inputArrays;
  SmallVector<ColumnBuffers> inputs;
  for (int column = 0; column < chunk.num_columns(); ++column) {
    inputArrays.push_back(chunk.column(column));
    ARROW_ASSIGN_OR_RAISE(ColumnBuffers buffers, inputBuffers(inputArrays.back()));
    inputs.push_back(buffers);
  }

  // Nothing widens a chunk, so room for its own row count is enough.
  std::vector<std::shared_ptr<arrow::ArrayData>> outputData;
  SmallVector<ColumnBuffers> outputs;
  for (const std::shared_ptr<arrow::Field> &field : outputSchema->fields()) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ArrayData> data, allocateOutput(*field, rows));
    outputs.push_back(outputBuffers(*data));
    outputData.push_back(std::move(data));
  }

  SmallVector<void *> inputPointers = flatten(inputs);
  SmallVector<void *> outputPointers = flatten(outputs);

  int64_t written = 0;
  unit(/*start=*/0, /*stride=*/1, rows, inputPointers.data(), outputPointers.data(), &written);

  arrow::ArrayVector arrays;
  for (std::shared_ptr<arrow::ArrayData> &data : outputData) {
    data->length = written;
    data->null_count = arrow::kUnknownNullCount;
    arrays.push_back(arrow::MakeArray(data));
  }
  return arrow::RecordBatch::Make(outputSchema, written, std::move(arrays));
}

} // namespace

FailureOr<PlanInputs> mlir::meld::planInputs(ModuleOp module) {
  PlanInputs inputs;

  for (PlanOp planOp : module.getOps<PlanOp>()) {
    for (RootOp rootOp : planOp.getBody().getOps<RootOp>()) {
      NamedTableOp scanOp = scanOf(rootOp);
      if (!scanOp)
        return rootOp.emitError() << "the root does not read a table";

      SmallVector<StringRef> columns =
          llvm::to_vector(scanOp.getColumns().getAsValueRange<StringAttr>());
      arrow::Result<std::shared_ptr<arrow::Schema>> schema =
          toArrowSchema(scanOp.getResult().getType(), columns);
      if (!schema.ok())
        return scanOp.emitError() << "the table has no Arrow schema: " << schema.status().message();

      inputs.push_back({tableName(scanOp), *schema});
    }
  }
  return inputs;
}

FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
mlir::meld::runPlan(ModuleOp module, const PlanInputs &inputs,
                    const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables, unsigned threads,
                    int64_t chunkRows) {
  // What each root produces has to be read off the plan before compiling,
  // because compiling replaces the plan with its code. What each root reads
  // is in `inputs`, which the caller read off it for the same reason.
  struct RootShape {
    std::string tableName;
    std::shared_ptr<arrow::Schema> outputSchema;
  };
  SmallVector<RootShape> shapes;

  for (PlanOp planOp : module.getOps<PlanOp>()) {
    for (RootOp rootOp : planOp.getBody().getOps<RootOp>()) {
      SmallVector<StringRef> names =
          llvm::to_vector(rootOp.getNames().getAsValueRange<StringAttr>());
      arrow::Result<std::shared_ptr<arrow::Schema>> schema =
          toArrowSchema(rootOp.getRelationType(), names);
      if (!schema.ok())
        return rootOp.emitError() << "the result has no Arrow schema: "
                                  << schema.status().message();

      shapes.push_back({inputs[shapes.size()].tableName, *schema});
    }
  }

  Location loc = module.getLoc();
  FailureOr<std::unique_ptr<JitEngine>> engine = JitEngine::compile(module);
  if (failed(engine))
    return failure();

  std::vector<std::shared_ptr<arrow::Table>> outputs;
  for (auto [index, shape] : llvm::enumerate(shapes)) {
    FailureOr<ExecutionUnitFn> unit = (*engine)->lookupUnit(index);
    if (failed(unit))
      return emitError(loc) << "the compiled plan has no unit " << index;

    auto table = tables.find(shape.tableName);
    if (table == tables.end())
      return emitError(loc) << "no table bound to '" << shape.tableName << "'";

    // The chunks of a table are independent, so they are the unit of
    // parallelism: each produces its own output chunk, and the results
    // concatenate without any row moving twice.
    std::vector<std::shared_ptr<arrow::RecordBatch>> chunks;
    arrow::TableBatchReader reader(*table->second);
    if (chunkRows > 0)
      reader.set_chunksize(chunkRows);
    while (true) {
      std::shared_ptr<arrow::RecordBatch> chunk;
      if (arrow::Status status = reader.ReadNext(&chunk); !status.ok())
        return emitError(loc) << "could not read '" << shape.tableName
                              << "' in chunks: " << status.message();
      if (!chunk)
        break;
      chunks.push_back(std::move(chunk));
    }

    unsigned workers = std::max(1u, std::min<unsigned>(threads, chunks.size()));
    llvm::DefaultThreadPool pool(llvm::hardware_concurrency(workers));

    using ChunkResult = arrow::Result<std::shared_ptr<arrow::RecordBatch>>;
    std::vector<std::shared_future<ChunkResult>> pending;
    pending.reserve(chunks.size());
    for (const std::shared_ptr<arrow::RecordBatch> &chunk : chunks)
      pending.push_back(
          pool.async([&, chunk] { return runChunk(*unit, *chunk, shape.outputSchema); }));

    std::vector<std::shared_ptr<arrow::RecordBatch>> results;
    results.reserve(chunks.size());
    for (std::shared_future<ChunkResult> &task : pending) {
      ChunkResult result = task.get();
      if (!result.ok())
        return emitError(loc) << "could not run the plan: " << result.status().message();
      results.push_back(*result);
    }

    // A chunk every row of which was filtered out contributes nothing, and
    // an empty chunk in the result is only noise.
    llvm::erase_if(results, [](const std::shared_ptr<arrow::RecordBatch> &chunk) {
      return chunk->num_rows() == 0;
    });

    arrow::Result<std::shared_ptr<arrow::Table>> result =
        arrow::Table::FromRecordBatches(shape.outputSchema, results);
    if (!result.ok())
      return emitError(loc) << "could not assemble the result: " << result.status().message();

    outputs.push_back(*result);
  }

  return outputs;
}
