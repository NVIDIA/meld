//===- RunPlan.cpp - Running a plan over Arrow tables -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/RunPlan.h"

#include "meld/Config.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/CudaDevice.h"
#include "meld/Execution/CudfRunner.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/JitEngine.h"
#include "meld/Execution/PtxCompiler.h"
#include "meld/Runtime/GroupTable.h"

#include "mlir/IR/Diagnostics.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ThreadPool.h"

#include <arrow/api.h>

#include <algorithm>
#include <functional>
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

/// How many bytes one value of `type` takes, or nothing when the runtime
/// has no reading of the type. A boolean is a bit and takes none of its
/// own. A date is the day count it is stored as and a timestamp the tick
/// count, which is how the generated code reads them too.
std::optional<int32_t> valueBytes(const arrow::DataType &type) {
  switch (type.id()) {
  case arrow::Type::BOOL:
    return 0;
  case arrow::Type::INT8:
    return 1;
  case arrow::Type::INT16:
    return 2;
  case arrow::Type::INT32:
  case arrow::Type::DATE32:
  case arrow::Type::FLOAT:
    return 4;
  case arrow::Type::INT64:
  case arrow::Type::TIMESTAMP:
  case arrow::Type::DOUBLE:
    return 8;
  default:
    return std::nullopt;
  }
}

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

/// The chunks of `table`, each of at most `cap` rows, or as the table has
/// them when `cap` is zero.
arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> chunksOf(const arrow::Table &table,
                                                                         int64_t cap) {
  std::vector<std::shared_ptr<arrow::RecordBatch>> chunks;
  arrow::TableBatchReader reader(table);
  if (cap > 0)
    reader.set_chunksize(cap);
  while (true) {
    std::shared_ptr<arrow::RecordBatch> chunk;
    ARROW_RETURN_NOT_OK(reader.ReadNext(&chunk));
    if (!chunk)
      break;
    chunks.push_back(std::move(chunk));
  }
  return chunks;
}

/// The aggregation a root ends in, empty value when it's a non-aggregating root.
struct Aggregation {
  bool aggregates = false;

  /// How many of the columns the root answers with are grouping keys.
  /// The measures are the columns after them.
  unsigned keys = 0;

  /// How the running totals the chunks leave behind combine, one per
  /// measure, in the order the measure columns appear.
  SmallVector<AggregateKind> measures;

  bool groups() const { return keys != 0; }
};

/// Something that runs one compiled unit over one chunk. Where the unit
/// runs is the whole of what the two targets disagree about: chunking,
/// combining running totals and assembling the answer are the same work
/// either way, and are done once, above this.
using ChunkRunner = std::function<arrow::Result<std::shared_ptr<arrow::RecordBatch>>(
    const arrow::RecordBatch &, const std::shared_ptr<arrow::Schema> &)>;

/// Runs `unit` over one chunk on this machine and returns the rows it
/// produced. A unit that groups reads its output buffers as a hash table,
/// so it is given more room in them than the rows it will answer with.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
runChunk(ExecutionUnitFn unit, const arrow::RecordBatch &chunk,
         const std::shared_ptr<arrow::Schema> &outputSchema, const Aggregation &aggregation) {
  bool grouped = aggregation.groups();
  int64_t rows = chunk.num_rows();
  int64_t slots = grouped ? groupTableCapacity(rows) : rows;

  // The arrays are held on to as well as their pointers, because compacting
  // a sliced array produces a new one that has to outlive the call.
  std::vector<std::shared_ptr<arrow::Array>> inputArrays;
  SmallVector<ColumnBuffers> inputs;
  for (int column = 0; column < chunk.num_columns(); ++column) {
    inputArrays.push_back(chunk.column(column));
    ARROW_ASSIGN_OR_RAISE(ColumnBuffers buffers, inputBuffers(inputArrays.back()));
    inputs.push_back(buffers);
  }

  // Nothing widens a chunk, so room for its own row count is enough, bar
  // the slots a table needs over and above the groups it holds.
  std::vector<std::shared_ptr<arrow::ArrayData>> outputData;
  SmallVector<ColumnBuffers> outputs;
  SmallVector<MeldColumn> outputColumns;
  for (const std::shared_ptr<arrow::Field> &field : outputSchema->fields()) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ArrayData> data, allocateOutput(*field, slots));
    outputs.push_back(outputBuffers(*data));

    if (grouped) {
      // All the runtime does with a column is move a value from one slot
      // to another, so all it is told is how wide one is. The Arrow types
      // are here and nowhere in the generated code, so this is where the
      // width is worked out.
      std::optional<int32_t> bytes = valueBytes(*field->type());
      if (!bytes)
        return arrow::Status::NotImplemented("no grouping of a column of type ",
                                             field->type()->ToString());
      outputColumns.push_back(MeldColumn{outputs.back().values,
                                         static_cast<uint8_t *>(outputs.back().validity), *bytes});
    }

    outputData.push_back(std::move(data));
  }

  SmallVector<void *> inputPointers = flatten(inputs);
  SmallVector<void *> outputPointers = flatten(outputs);

  // What the columns cannot say about the table follows them. The occupancy
  // bitmap arrives zeroed, which is an empty table.
  std::shared_ptr<arrow::Buffer> occupancy;
  MeldGroupTable groupTable{};
  if (grouped) {
    ARROW_ASSIGN_OR_RAISE(occupancy, arrow::AllocateEmptyBitmap(slots));
    groupTable =
        MeldGroupTable{outputColumns.data(), static_cast<int32_t>(outputColumns.size()),
                       static_cast<int32_t>(aggregation.keys), occupancy->mutable_data(), slots};
    outputPointers.push_back(&groupTable);
  }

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

/// Runs `runner` over every chunk, `threads` of them at once. The chunks
/// are independent, so on the CPU this is the whole of the parallelism:
/// nothing is shared, and each call writes only its own output buffers.
/// A GPU runner is called with one thread, because its parallelism is
/// within a chunk rather than across them.
arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>>
runChunks(const ChunkRunner &runner, ArrayRef<std::shared_ptr<arrow::RecordBatch>> chunks,
          const std::shared_ptr<arrow::Schema> &outputSchema, unsigned threads) {
  unsigned workers = std::max(1u, std::min<unsigned>(threads, chunks.size()));
  llvm::DefaultThreadPool pool(llvm::hardware_concurrency(workers));

  using ChunkResult = arrow::Result<std::shared_ptr<arrow::RecordBatch>>;
  std::vector<std::shared_future<ChunkResult>> pending;
  pending.reserve(chunks.size());
  for (const std::shared_ptr<arrow::RecordBatch> &chunk : chunks)
    pending.push_back(pool.async([&, chunk] { return runner(*chunk, outputSchema); }));

  std::vector<std::shared_ptr<arrow::RecordBatch>> results;
  results.reserve(chunks.size());
  for (std::shared_future<ChunkResult> &task : pending) {
    ChunkResult result = task.get();
    if (!result.ok())
      return result.status();
    results.push_back(*result);
  }
  return results;
}

FailureOr<Aggregation> aggregationOf(RootOp rootOp, SymbolTable &planSymbols) {
  Aggregation aggregation;

  auto yieldOp = cast<YieldOp>(rootOp.getBody().front().getTerminator());
  auto aggregateOp = dyn_cast_or_null<AggregateOp>(yieldOp.getValues().front().getDefiningOp());
  if (!aggregateOp)
    return aggregation;

  aggregation.aggregates = true;
  auto keysYield = cast<YieldOp>(aggregateOp.getKeys().front().getTerminator());
  aggregation.keys = keysYield.getValues().size();

  auto measuresYield = cast<YieldOp>(aggregateOp.getMeasures().front().getTerminator());
  for (Value yielded : measuresYield.getValues()) {
    auto measureOp = cast<MeasureOp>(yielded.getDefiningOp());
    auto functionOp = planSymbols.lookup<FunctionOp>(measureOp.getCallee());
    if (!functionOp)
      return measureOp.emitError() << "callee is not declared in this plan";

    StringRef key = functionOp.getName();
    std::optional<AggregateKind> kind = aggregateKindOf(key);
    if (!kind)
      return measureOp.emitError() << "no combining for the aggregate function '" << key << "'";
    aggregation.measures.push_back(*kind);
  }
  return aggregation;
}

/// Folds one column of the running totals the chunks left behind into the
/// single value it answers with, as a one-row array.
template <typename ArrowType>
arrow::Result<std::shared_ptr<arrow::Array>>
combineColumn(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials, int column,
              AggregateKind kind, const arrow::Field &field) {
  using CType = typename ArrowType::c_type;

  CType running{};
  bool seen = false;
  for (const std::shared_ptr<arrow::RecordBatch> &partial : partials) {
    const auto &values =
        static_cast<const arrow::NumericArray<ArrowType> &>(*partial->column(column));
    for (int64_t row = 0; row < values.length(); ++row) {
      // A chunk that saw no rows left a NULL behind, and a NULL is not a
      // value: it moves neither the running total nor the flag.
      if (values.IsNull(row))
        continue;

      CType value = values.Value(row);
      if (!seen) {
        running = value;
        seen = true;
        continue;
      }
      switch (kind) {
      // Combining is not repeating: a count of counts is their sum.
      case AggregateKind::Count:
      case AggregateKind::Sum:
        running += value;
        break;
      case AggregateKind::Min:
        running = std::min(running, value);
        break;
      case AggregateKind::Max:
        running = std::max(running, value);
        break;
      }
    }
  }

  std::shared_ptr<arrow::Buffer> values;
  ARROW_ASSIGN_OR_RAISE(values, arrow::AllocateBuffer(sizeof(CType)));
  // Nothing seen leaves the zero a count of no rows answers with; a SUM, MIN
  // or MAX of no rows says so with its validity bit instead.
  *reinterpret_cast<CType *>(values->mutable_data()) = running;

  std::shared_ptr<arrow::Buffer> validity;
  if (field.nullable()) {
    ARROW_ASSIGN_OR_RAISE(validity, arrow::AllocateEmptyBitmap(1));
    if (seen)
      arrow::bit_util::SetBit(validity->mutable_data(), 0);
  }

  return arrow::MakeArray(
      arrow::ArrayData::Make(field.type(), 1, {std::move(validity), std::move(values)}));
}

arrow::Result<std::shared_ptr<arrow::Array>>
combineColumnOf(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials, int column,
                AggregateKind kind, const arrow::Field &field) {
  switch (field.type()->id()) {
  case arrow::Type::INT8:
    return combineColumn<arrow::Int8Type>(partials, column, kind, field);
  case arrow::Type::INT16:
    return combineColumn<arrow::Int16Type>(partials, column, kind, field);
  case arrow::Type::INT32:
    return combineColumn<arrow::Int32Type>(partials, column, kind, field);
  case arrow::Type::INT64:
    return combineColumn<arrow::Int64Type>(partials, column, kind, field);
  case arrow::Type::FLOAT:
    return combineColumn<arrow::FloatType>(partials, column, kind, field);
  case arrow::Type::DOUBLE:
    return combineColumn<arrow::DoubleType>(partials, column, kind, field);
  case arrow::Type::DATE32:
    return combineColumn<arrow::Date32Type>(partials, column, kind, field);
  case arrow::Type::TIMESTAMP:
    return combineColumn<arrow::TimestampType>(partials, column, kind, field);
  default:
    return arrow::Status::NotImplemented("no combining for ", field.type()->ToString());
  }
}

/// Folds the rows the chunks left behind into the one row the plan asked
/// for, which is what makes the answer the same however the input was
/// chunked. No rows at all is still an answer, and this is where it comes
/// from: a total of nothing is NULL, a count of nothing is zero.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
combinePartials(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials,
                ArrayRef<AggregateKind> measures, const std::shared_ptr<arrow::Schema> &schema) {
  arrow::ArrayVector columns;
  columns.reserve(measures.size());
  for (auto [column, kind] : llvm::enumerate(measures)) {
    ARROW_ASSIGN_OR_RAISE(
        std::shared_ptr<arrow::Array> combined,
        combineColumnOf(partials, static_cast<int>(column), kind, *schema->field(column)));
    columns.push_back(std::move(combined));
  }
  return arrow::RecordBatch::Make(schema, /*num_rows=*/1, std::move(columns));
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
                    const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables,
                    const RunOptions &options) {
  if (!isAvailable(options.target))
    return emitError(module.getLoc()) << "cannot run on the " << targetName(options.target)
                                      << " target: " << unavailableBecause(options.target);

  // cuDF is not another way of compiling the plan but another thing to
  // run it, so it takes the plan as it stands and none of what follows
  // applies to it.
#if MELD_ENABLE_CUDF
  if (options.target == Target::Cudf)
    return runPlanWithCudf(module, tables);
#endif

  // What each root produces has to be read off the plan before compiling,
  // because compiling replaces the plan with its code. What each root reads
  // is in `inputs`, which the caller read off it for the same reason.
  struct RootShape {
    std::string tableName;
    std::shared_ptr<arrow::Schema> outputSchema;
    /// What the root's chunks leave behind for the runtime to fold
    /// together, or nothing much when the root does not aggregate.
    Aggregation aggregation;
  };
  SmallVector<RootShape> shapes;

  for (PlanOp planOp : module.getOps<PlanOp>()) {
    SymbolTable planSymbols(planOp);

    for (RootOp rootOp : planOp.getBody().getOps<RootOp>()) {
      SmallVector<StringRef> names =
          llvm::to_vector(rootOp.getNames().getAsValueRange<StringAttr>());
      arrow::Result<std::shared_ptr<arrow::Schema>> schema =
          toArrowSchema(rootOp.getRelationType(), names);
      if (!schema.ok())
        return rootOp.emitError() << "the result has no Arrow schema: "
                                  << schema.status().message();

      FailureOr<Aggregation> aggregation = aggregationOf(rootOp, planSymbols);
      if (failed(aggregation))
        return failure();

      shapes.push_back({inputs[shapes.size()].tableName, *schema, std::move(*aggregation)});
    }
  }

  Location loc = module.getLoc();

  // Compiling is where the targets part company, and the only place they
  // do: what comes back either way is something that runs one unit over
  // one chunk, and everything below works in those terms.
  std::function<FailureOr<ChunkRunner>(unsigned index, const Aggregation &)> unitRunner;
  std::unique_ptr<JitEngine> engine;
#if MELD_ENABLE_CUDA
  std::unique_ptr<CudaDevice> device;
#endif

  if (options.target == Target::Cpu) {
    FailureOr<std::unique_ptr<JitEngine>> compiled = JitEngine::compile(module);
    if (failed(compiled))
      return failure();
    engine = std::move(*compiled);

    unitRunner = [&engine](unsigned index,
                           const Aggregation &aggregation) -> FailureOr<ChunkRunner> {
      FailureOr<ExecutionUnitFn> unit = engine->lookupUnit(index);
      if (failed(unit))
        return failure();
      return ChunkRunner([unit = *unit, aggregation](const arrow::RecordBatch &chunk,
                                                     const std::shared_ptr<arrow::Schema> &schema) {
        return runChunk(unit, chunk, schema, aggregation);
      });
    };
  } else {
#if MELD_ENABLE_CUDA
    arrow::Result<std::unique_ptr<CudaDevice>> opened = CudaDevice::open();
    if (!opened.ok())
      return emitError(loc) << opened.status().message();
    device = std::move(*opened);

    // Compiled for the card that is actually here, rather than for the
    // floor every card can load: the driver would assemble either, but
    // there is no reason to hide the card's own instructions from it.
    FailureOr<std::string> ptx = compileToPtx(module, device->architecture());
    if (failed(ptx))
      return failure();
    if (arrow::Status status = device->load(*ptx); !status.ok())
      return emitError(loc) << status.message();

    LaunchShape requested{options.blockSize, options.gridSize};
    unitRunner = [&device, requested](unsigned index,
                                      const Aggregation &aggregation) -> FailureOr<ChunkRunner> {
      std::string name = executionUnitPrefix + std::to_string(index);

      return ChunkRunner(
          [&device, requested, name, aggregates = aggregation.aggregates](
              const arrow::RecordBatch &chunk, const std::shared_ptr<arrow::Schema> &schema) {
            int64_t rows = chunk.num_rows();
            LaunchShape shape = requested.resolve(rows);
            // A lane that aggregates leaves one row and a lane with no rows
            // leaves none, so there are as many rows as the smaller of the
            // two. Anything else passes rows through at most.
            int64_t capacity = aggregates ? std::min<int64_t>(shape.lanes(), rows) : rows;
            return device->run(name, chunk, schema, std::max<int64_t>(capacity, 1), shape);
          });
    };
#else
    llvm_unreachable("an unavailable target was reported as available");
#endif
  }

  // A GPU's lanes are its parallelism, so its chunks go one at a time.
  unsigned chunkThreads = options.target == Target::Cpu ? options.threads : 1;

  std::vector<std::shared_ptr<arrow::Table>> outputs;
  for (auto [index, shape] : llvm::enumerate(shapes)) {
    FailureOr<ChunkRunner> unit = unitRunner(index, shape.aggregation);
    if (failed(unit))
      return emitError(loc) << "the compiled plan has no unit " << index;

    auto table = tables.find(shape.tableName);
    if (table == tables.end())
      return emitError(loc) << "no table bound to '" << shape.tableName << "'";

    // The chunks of a table are independent, so they are the unit of
    // parallelism: each produces its own output chunk, and the results
    // concatenate without any row moving twice.
    arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> chunks =
        chunksOf(*table->second, options.chunkRows);
    if (!chunks.ok())
      return emitError(loc) << "could not read '" << shape.tableName
                            << "' in chunks: " << chunks.status().message();

    arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>> results =
        runChunks(*unit, *chunks, shape.outputSchema, chunkThreads);
    if (!results.ok())
      return emitError(loc) << "could not run the plan: " << results.status().message();

    if (shape.aggregation.groups()) {
      // Two chunks can each meet the same group and each answer for it,
      // and folding those two rows into the one row the group is owed is
      // not written yet.
      if (results->size() > 1)
        return emitError(loc) << "no combining of a grouped aggregation across chunks yet; this "
                                 "one ran over "
                              << results->size() << " chunks";
    } else if (shape.aggregation.aggregates) {
      // Each chunk left rows of running totals behind, which is what kept
      // them independent: one row per CPU chunk, one per GPU lane that had
      // rows. Folding them is the rest of the aggregate, and small enough
      // to do here.
      arrow::Result<std::shared_ptr<arrow::RecordBatch>> combined =
          combinePartials(*results, shape.aggregation.measures, shape.outputSchema);
      if (!combined.ok())
        return emitError(loc) << "could not combine the running totals: "
                              << combined.status().message();

      results = std::vector<std::shared_ptr<arrow::RecordBatch>>{*combined};
    }

    // A chunk every row of which was filtered out contributes nothing, and
    // an empty chunk in the result is only noise.
    llvm::erase_if(*results, [](const std::shared_ptr<arrow::RecordBatch> &chunk) {
      return chunk->num_rows() == 0;
    });

    arrow::Result<std::shared_ptr<arrow::Table>> result =
        arrow::Table::FromRecordBatches(shape.outputSchema, *results);
    if (!result.ok())
      return emitError(loc) << "could not assemble the result: " << result.status().message();

    outputs.push_back(*result);
  }

  return outputs;
}
