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
#include "meld/Execution/ChunkReduction.h"
#include "meld/Execution/CpuChunkExecutor.h"
#include "meld/Execution/CudaDevice.h"
#include "meld/Execution/CudfRunner.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/JitEngine.h"
#include "meld/Execution/PtxCompiler.h"

#include "mlir/IR/Diagnostics.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ThreadPool.h"

#include <arrow/api.h>

#include <algorithm>
#include <future>
#include <memory>
#include <string>
#include <vector>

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

/// One root's execution unit and what it takes to run it over a chunk.
/// Where it runs is the whole of what the two targets disagree about:
/// chunking, combining running totals and assembling the answer are the
/// same work either way, and are done once, above this.
struct CompiledUnit {
  /// What the unit leaves behind in its output buffers, which is not
  /// something the chunk itself says.
  Aggregation aggregation;

  /// The machine code of the unit, when it runs on this machine.
  ExecutionUnitFn code = nullptr;

#if MELD_ENABLE_CUDA
  /// The card the unit was loaded onto, the name it answers to there and
  /// the shape its launches were asked to have, when it runs on a GPU.
  CudaDevice *device = nullptr;
  std::string kernel;
  GpuLaunchShape gpuLaunchShape;
#endif
};

/// The room one chunk's output buffers are given: enough rows for
/// whatever a unit may write there, running `rows` rows over `lanes`
/// lanes.
///
/// A lane that aggregates leaves one row and a lane with no rows leaves
/// none, so there are as many rows as the smaller of the two. Anything
/// else passes rows through at most, since nothing widens a chunk. A unit
/// that groups reads its buffers as one hash table shared by every lane
/// instead, and its room is the table's slots rather than a row per lane.
int64_t outputCapacity(const Aggregation &aggregation, int64_t rows, int64_t lanes) {
  int64_t capacity = aggregation.groups()     ? groupTableCapacity(rows)
                     : aggregation.aggregates ? std::min(lanes, rows)
                                              : rows;
  // Never nothing: an aggregating unit leaves a row behind whether it saw
  // one or not, so a chunk of no rows is still written to.
  return std::max<int64_t>(capacity, 1);
}

/// Runs a unit over one chunk on this machine and returns the rows it
/// produced.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
runChunkOnCpu(const CompiledUnit &unit, const arrow::RecordBatch &chunk,
              const std::shared_ptr<arrow::Schema> &outputSchema) {
  GroupShape groups{static_cast<int32_t>(unit.aggregation.keys)};
  // One thread runs the whole of a chunk, so it is the one lane there is.
  int64_t capacity = outputCapacity(unit.aggregation, chunk.num_rows(), /*lanes=*/1);

  ARROW_ASSIGN_OR_RAISE(CpuChunkExecutor prepared, CpuChunkExecutor::prepareInputAndOutput(
                                                       chunk, outputSchema, capacity, groups));
  return prepared.run(unit.code);
}

#if MELD_ENABLE_CUDA
/// Runs a unit over one chunk on the card it was loaded onto and returns
/// the rows it produced. The chunk going over to the card and its answer
/// coming back is the whole of what this does that the host does not.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
runChunkOnGpu(const CompiledUnit &unit, const arrow::RecordBatch &chunk,
              const std::shared_ptr<arrow::Schema> &outputSchema) {
  GroupShape groups{static_cast<int32_t>(unit.aggregation.keys)};
  GpuLaunchShape shape = unit.gpuLaunchShape.resolve(chunk.num_rows());
  int64_t capacity = outputCapacity(unit.aggregation, chunk.num_rows(), shape.lanes());

  ARROW_ASSIGN_OR_RAISE(CudaChunkExecutor prepared,
                        unit.device->prepareInputAndOutput(chunk, outputSchema, capacity, groups));
  return prepared.run(unit.kernel, shape);
}
#endif

/// Runs `unit` over every chunk, `threads` of them at once. The chunks
/// are independent, so on the CPU this is the whole of the parallelism:
/// nothing is shared, and each call writes only its own output buffers.
/// A unit on the GPU is given one thread, because its parallelism is
/// within a chunk rather than across them.
arrow::Result<std::vector<std::shared_ptr<arrow::RecordBatch>>>
dispatchChunks(const CompiledUnit &unit, ArrayRef<std::shared_ptr<arrow::RecordBatch>> chunks,
               const std::shared_ptr<arrow::Schema> &outputSchema, unsigned threads) {
  unsigned workers = std::max(1u, std::min<unsigned>(threads, chunks.size()));
  llvm::DefaultThreadPool pool(llvm::hardware_concurrency(workers));

  using ChunkResult = arrow::Result<std::shared_ptr<arrow::RecordBatch>>;
  std::vector<std::shared_future<ChunkResult>> pending;
  pending.reserve(chunks.size());
  for (const std::shared_ptr<arrow::RecordBatch> &chunk : chunks) {
    pending.push_back(pool.async([&, chunk]() -> ChunkResult {
#if MELD_ENABLE_CUDA
      if (unit.device)
        return runChunkOnGpu(unit, *chunk, outputSchema);
#endif
      return runChunkOnCpu(unit, *chunk, outputSchema);
    }));
  }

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

/// What a plan was compiled to, which is one of the two: the machine code
/// of its units, or the card its kernels were loaded onto. A plan is
/// compiled for one target, so whichever of the two is here is the one
/// its units run on.
struct CompiledPlan {
  std::shared_ptr<JitEngine> engine;
#if MELD_ENABLE_CUDA
  std::unique_ptr<CudaDevice> gpuDevice;
  GpuLaunchShape gpuLaunchShape;
#endif
};

/// The `index`th unit of `plan`, wherever the plan was compiled to run
/// it, or nothing when the plan has no such unit.
FailureOr<CompiledUnit> compiledUnitOf(const CompiledPlan &plan, unsigned index,
                                       const Aggregation &aggregation) {
  CompiledUnit unit;
  unit.aggregation = aggregation;

#if MELD_ENABLE_CUDA
  if (plan.gpuDevice) {
    unit.device = plan.gpuDevice.get();
    unit.kernel = executionUnitPrefix + std::to_string(index);
    unit.gpuLaunchShape = plan.gpuLaunchShape;
    return unit;
  }
#endif

  FailureOr<ExecutionUnitFn> code = plan.engine->lookupUnit(index);
  if (failed(code))
    return failure();
  unit.code = *code;
  return unit;
}

FailureOr<Aggregation> aggregationOf(AggregateOp aggregateOp, SymbolTable &planSymbols) {
  Aggregation aggregation;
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

/// The names the columns a unit writes go by, where the answer's columns
/// are a choice among them. Nothing reads these — the answer is assembled
/// under the root's own names — but a schema has to have them, so a
/// column the answer keeps borrows the name it has there and a column a
/// projection drops is named for where it sits.
SmallVector<std::string> unitColumnNames(ArrayRef<StringRef> answerNames,
                                         ArrayRef<unsigned> answerColumns, size_t columns) {
  SmallVector<std::string> names(columns);
  for (auto [answer, column] : llvm::enumerate(answerColumns))
    if (names[column].empty())
      names[column] = answerNames[answer].str();
  for (auto [column, name] : llvm::enumerate(names))
    if (name.empty())
      name = "column" + std::to_string(column);
  return names;
}

/// `chunk` with its columns put in the order `columns` asks for, under
/// `schema`. Nothing moves but the pointers to the columns.
std::shared_ptr<arrow::RecordBatch> chooseColumns(const arrow::RecordBatch &chunk,
                                                  ArrayRef<unsigned> columns,
                                                  const std::shared_ptr<arrow::Schema> &schema) {
  arrow::ArrayVector chosen;
  chosen.reserve(columns.size());
  for (unsigned column : columns)
    chosen.push_back(chunk.column(column));
  return arrow::RecordBatch::Make(schema, chunk.num_rows(), std::move(chosen));
}

// What each root produces has to be read off the plan before compiling,
// because compiling replaces the plan with its code. What each root reads
// is in `inputs`, which the caller read off it for the same reason.
struct RootShape {
  std::string tableName;

  /// The columns the compiled unit writes, and so the ones a chunk's
  /// running totals are combined in. They are the root's own, except
  /// where a projection above an aggregation chooses among the keys and
  /// measures: a unit writes the keys and the measures themselves, in
  /// the one order the group table and the combining know.
  std::shared_ptr<arrow::Schema> unitOutputSchema;

  /// The columns the root answers with, which are the unit's chosen
  /// among: `answerColumns` says which of the unit's columns each of the
  /// answer's is, reordered, dropped and repeated as the root asked. It
  /// is empty where the answer is the unit's columns as they stand,
  /// which is every root that chooses nothing.
  std::shared_ptr<arrow::Schema> answerSchema;
  SmallVector<unsigned> answerColumns;

  /// What the root's chunks leave behind for the runtime to fold
  /// together, or nothing much when the root does not aggregate.
  Aggregation aggregation;
};

FailureOr<RootShape> rootShapeOf(RootOp rootOp, SymbolTable &planSymbols, StringRef tableName) {
  SmallVector<StringRef> names = llvm::to_vector(rootOp.getNames().getAsValueRange<StringAttr>());
  arrow::Result<std::shared_ptr<arrow::Schema>> answerSchema =
      toArrowSchema(rootOp.getRelationType(), names);
  if (!answerSchema.ok())
    return rootOp.emitError() << "the result has no Arrow schema: "
                              << answerSchema.status().message();

  AggregateAnswer answer = aggregateAnswerOf(rootOp);
  FailureOr<Aggregation> aggregation = aggregationOf(answer.aggregateOp, planSymbols);
  if (failed(aggregation))
    return failure();

  RootShape shape{std::string(tableName), *answerSchema, *answerSchema, answer.columns,
                  std::move(*aggregation)};
  if (answer.columns.empty())
    return shape;

  // A unit writes what it worked out, which the answer chooses among, so
  // its columns are the aggregation's rather than the root's.
  RelationType unitType = answer.aggregateOp.getResult().getType();
  SmallVector<std::string> unitNames =
      unitColumnNames(names, answer.columns, unitType.getFieldTypes().size());
  arrow::Result<std::shared_ptr<arrow::Schema>> unitOutputSchema = toArrowSchema(
      unitType,
      llvm::map_to_vector(unitNames, [](const std::string &name) { return StringRef(name); }));
  if (!unitOutputSchema.ok())
    return rootOp.emitError() << "the keys and measures have no Arrow schema: "
                              << unitOutputSchema.status().message();
  shape.unitOutputSchema = *unitOutputSchema;
  return shape;
}

FailureOr<SmallVector<RootShape>> rootShapes(ModuleOp module, const PlanInputs &inputs) {
  SmallVector<RootShape> shapes;
  for (PlanOp planOp : module.getOps<PlanOp>()) {
    SymbolTable planSymbols(planOp);
    for (RootOp rootOp : planOp.getBody().getOps<RootOp>()) {
      FailureOr<RootShape> shape =
          rootShapeOf(rootOp, planSymbols, inputs[shapes.size()].tableName);
      if (failed(shape))
        return failure();
      shapes.push_back(std::move(*shape));
    }
  }
  return shapes;
}

FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
runCompiledPlan(const CompiledPlan &compiledPlan, const SmallVector<RootShape> &shapes,
                ModuleOp module, const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables,
                const RunOptions &options) {
  Location loc = module.getLoc();
  // A GPU's lanes are its parallelism, so its chunks go one at a time.
  unsigned chunkThreads = options.target == Target::Cpu ? options.threads : 1;
  std::vector<std::shared_ptr<arrow::Table>> outputs;
  for (auto [index, shape] : llvm::enumerate(shapes)) {
    FailureOr<CompiledUnit> unit = compiledUnitOf(compiledPlan, index, shape.aggregation);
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
        dispatchChunks(*unit, *chunks, shape.unitOutputSchema, chunkThreads);
    if (!results.ok())
      return emitError(loc) << "could not run the plan: " << results.status().message();

    if (shape.aggregation.aggregates) {
      // Each chunk left rows of running totals behind, which is what kept
      // them independent: one row per group it met, and a chunk that
      // groups by nothing meets the one group. Folding the rows a group
      // was left by different chunks is the rest of the aggregate, and
      // small enough to do here.
      arrow::Result<std::shared_ptr<arrow::RecordBatch>> combined =
          combinePartials(*results, shape.aggregation, shape.unitOutputSchema);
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

    // Where the root asked for its columns in an order of its own, this
    // is the whole of what that costs. It is left until here because a
    // measure is not what it will answer with until the chunks have been
    // folded together, and a key is not where it will answer from.
    if (!shape.answerColumns.empty())
      for (std::shared_ptr<arrow::RecordBatch> &chunk : *results)
        chunk = chooseColumns(*chunk, shape.answerColumns, shape.answerSchema);

    arrow::Result<std::shared_ptr<arrow::Table>> result =
        arrow::Table::FromRecordBatches(shape.answerSchema, *results);
    if (!result.ok())
      return emitError(loc) << "could not assemble the result: " << result.status().message();

    outputs.push_back(*result);
  }
  return outputs;
}

FailureOr<CompiledPlan> compilePlan(ModuleOp module, const RunOptions &options) {
  CompiledPlan compiledPlan;
  if (options.target == Target::Cpu) {
    FailureOr<std::shared_ptr<JitEngine>> compiled = JitEngine::compile(module);
    if (failed(compiled))
      return failure();
    compiledPlan.engine = std::move(*compiled);
  } else {
#if MELD_ENABLE_CUDA
    arrow::Result<std::unique_ptr<CudaDevice>> opened = CudaDevice::open();
    if (!opened.ok())
      return emitError(module.getLoc()) << opened.status().message();
    compiledPlan.gpuDevice = std::move(*opened);
    FailureOr<std::string> ptx = compileToPtx(module, compiledPlan.gpuDevice->architecture());
    if (failed(ptx))
      return failure();
    if (arrow::Status status = compiledPlan.gpuDevice->load(*ptx); !status.ok())
      return emitError(module.getLoc()) << status.message();
    compiledPlan.gpuLaunchShape = GpuLaunchShape{options.blockSize, options.gridSize};
#else
    llvm_unreachable("an unavailable target was reported as available");
#endif
  }
  return compiledPlan;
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

  const auto shapes = rootShapes(module, inputs);
  if (failed(shapes))
    return failure();

  const auto compiledPlan = compilePlan(module, options);
  if (failed(compiledPlan))
    return failure();

  return runCompiledPlan(*compiledPlan, *shapes, module, tables, options);
}
