//===- RunPlan.cpp - Running a plan over Arrow tables -----------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/RunPlan.h"

#include "meld/Config.h"
#include "meld/Conversion/MeasureLayout.h"
#include "meld/Dialect/Codec/IR/CodecDialect.h"
#include "meld/Dialect/Codec/IR/CodecOps.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/AnswerDecode.h"
#include "meld/Execution/AnswerOrdering.h"
#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/BuildSideTable.h"
#include "meld/Execution/ChunkReduction.h"
#include "meld/Execution/CpuLaunchExecutor.h"
#include "meld/Execution/CudaDevice.h"
#include "meld/Execution/CudfRunner.h"
#include "meld/Execution/DeviceRunner.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/FragmentCache.h"
#include "meld/Execution/GroupTable.h"
#include "meld/Execution/GroupTableStorage.h"
#include "meld/Execution/JitEngine.h"
#include "meld/Execution/LiteralBuffer.h"
#include "meld/Execution/PtxCompiler.h"
#include "meld/Support/Fatal.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/ThreadPool.h"

#include <arrow/api.h>

#include <algorithm>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

using namespace mlir;
using namespace mlir::meld;

class mlir::meld::BuiltJoinTables {
public:
#if MELD_ENABLE_CUDA
  /// The card the tables on a card were built on, which outlasts them.
  std::unique_ptr<CudaDevice> device;
#endif

  /// Each root's tables, in the order its unit probes them.
  std::vector<std::vector<BuildSideTable>> roots;
};

namespace {

/// The dotted name a table named in `parts` is known by.
std::string tableName(ArrayAttr parts) {
  std::string name;
  llvm::raw_string_ostream stream(name);
  llvm::interleave(
      parts.getAsValueRange<StringAttr>(), stream, [&](StringRef part) { stream << part; }, ".");
  return name;
}

/// The dotted name a scan is known by.
std::string tableName(NamedTableOp scanOp) { return tableName(scanOp.getTable()); }

/// A column a grouping key reads, named as the plan named it. Both parts
/// are empty for a key that computes rather than reading one.
struct KeyColumn {
  std::string table;
  std::string column;
};

/// What one call of a unit reads, laid out as the ABI hands it over: every
/// fragment of every input, one input's after the ones before it, and how
/// many of them each input was given. One launch on a GPU, one thread's
/// work on the CPU.
struct Launch {
  SmallVector<const Fragment *> fragments;
  SmallVector<int64_t> fragmentCounts;

  /// Adds `input`'s fragments after the ones already here, which is what
  /// makes it the next input the unit reads.
  void addInput(ArrayRef<const Fragment *> input) {
    llvm::append_range(fragments, input);
    fragmentCounts.push_back(static_cast<int64_t>(input.size()));
  }

  /// The rows of one of the inputs, every fragment of it counted.
  int64_t rowsOf(unsigned input) const {
    int64_t first = 0;
    for (int64_t count : ArrayRef(fragmentCounts).take_front(input))
      first += count;

    int64_t total = 0;
    for (const auto &fragment : ArrayRef(fragments).slice(first, fragmentCounts[input]))
      total += fragment->rows;
    return total;
  }

  /// The rows this call was given to run: the table it reads first, which
  /// is the one fragmented between the launches, and the one its outermost
  /// loop walks. There is always a first, a root that reads no table being
  /// no root at all.
  int64_t drivingRows() const { return rowsOf(0); }

  /// The rows the innermost loop runs, and so the most rows this call can
  /// answer with: one for every way of choosing a row of each input,
  /// except that `reach` gives an input one bucket of a join's table
  /// rather than all of its rows. A negative entry is an input reached
  /// whole. An input `reachedUnmatched` says of is reached once at least.
  arrow::Result<int64_t> pairedRows(ArrayRef<int64_t> reach = {},
                                    ArrayRef<bool> reachedUnmatched = {}) const {
    int64_t total = 1;
    for (unsigned input = 0, inputs = fragmentCounts.size(); input < inputs; ++input) {
      int64_t reached = input < reach.size() && reach[input] >= 0 ? reach[input] : rowsOf(input);
      if (input < reachedUnmatched.size() && reachedUnmatched[input])
        reached = std::max<int64_t>(reached, 1);
      int64_t paired = 0;
      if (llvm::MulOverflow(total, reached, paired))
        return arrow::Status::ExecutionError("pairing ", total, " rows with an input of ", reached,
                                             " makes more rows than a count of them holds");
      total = paired;
    }
    return total;
  }
};

/// Which fragments of the driving table are run together, and so how many
/// calls of a unit there are and what each of them sees.
///
/// On a GPU a fragment's origin decides, and nothing else: the fragments
/// of one origin always land on the same device, so what a device is given
/// does not shift from one run to the next, and everything a device is
/// given goes in one launch. That is where the launches come from — one
/// per device with anything to do — and it is why a single-GPU machine
/// runs a table in a single launch, with one set of buffers and one group
/// table rather than a partial answer per record batch to fold afterwards.
///
/// On the CPU a call is a thread, because that is where the parallelism
/// is: nothing is shared between calls, so the fragments are dealt out in
/// contiguous shares and each thread reads its own. Fewer, larger calls
/// than there are fragments, which is also fewer rows of running totals
/// left for the folding.
std::vector<SmallVector<const Fragment *>> sharesOf(ArrayRef<Fragment> fragments, Target target,
                                                    unsigned devices, unsigned threads) {
  if (fragments.empty())
    return {};

  std::vector<SmallVector<const Fragment *>> shares;
  if (target != Target::Cpu) {
    // Hashing the origin rather than counting the fragments off is what
    // ties a file to a device: the same file is read by the same card
    // whichever fragments it turns out to hold, and whatever else is being
    // read beside it.
    unsigned deviceCount = std::max(1u, devices);
    shares.resize(deviceCount);
    for (const Fragment &fragment : fragments)
      shares[llvm::hash_value(fragment.origin) % deviceCount].push_back(&fragment);
  } else {
    unsigned workers = std::max(1u, std::min<unsigned>(threads, fragments.size()));
    shares.resize(workers);
    for (auto [index, fragment] : llvm::enumerate(fragments)) {
      // Contiguous shares, the first few a fragment longer where the
      // fragments do not divide evenly among the threads.
      shares[index * workers / fragments.size()].push_back(&fragment);
    }
  }
  llvm::erase_if(shares, [](ArrayRef<const Fragment *> share) { return share.empty(); });
  return shares;
}

/// The calls of a unit that reads `inputs`, in the order the unit counts
/// them: one per share the fragments of the first are dealt out in, each
/// also handed every fragment of all the others.
///
/// Only the first is fragmented. It is the table the unit's outermost loop
/// runs, so fragmenting it is what makes the calls independent; a row of
/// any other may pair with a row of any fragment of it, so every call
/// needs the whole of it.
std::vector<Launch> launchesOf(ArrayRef<std::vector<Fragment>> inputs, Target target,
                               unsigned devices, unsigned threads) {
  if (inputs.empty())
    return {};

  std::vector<Launch> launches;
  for (auto &share : sharesOf(inputs.front(), target, devices, threads)) {
    Launch launch;
    launch.addInput(share);
    launches.push_back(std::move(launch));
  }

  for (const auto &input : inputs.drop_front()) {
    auto whole = llvm::map_to_vector(input, [](const Fragment &fragment) { return &fragment; });
    for (Launch &launch : launches)
      launch.addInput(whole);
  }
  return launches;
}

/// One root's execution unit and what it takes to run it over a launch.
/// Where it runs is the whole of what the two targets disagree about:
/// splitting the input, combining running totals and assembling the answer
/// are the same work either way, and are done once, above this.
struct CompiledUnit {
  /// What the unit leaves behind in its output buffers, which is not
  /// something the fragments themselves say.
  Aggregation aggregation;

  /// The machine code of the unit, when it runs on this machine.
  ExecutionUnitFn code = nullptr;

  /// The unit's literal buffer, owned by the compiled plan it came out
  /// of. Empty for a unit that reads none.
  ArrayRef<uint8_t> literals;

#if MELD_ENABLE_CUDA
  /// The card the unit was loaded onto, the name it answers to there and
  /// the shape its launches were asked to have, when it runs on a GPU.
  CudaDevice *device = nullptr;
  std::string kernel;
  GpuLaunchShape gpuLaunchShape;
#endif

  /// What `RunOptions::groupTableSlots` asked for, or nothing, and the
  /// kind of table the unit was built to fill in.
  int64_t groupTableSlots = 0;
  StringRef groupTable;

  /// What `RunOptions::expectedGroups` estimated, or nothing.
  int64_t expectedGroups = 0;

  /// The columns the unit groups by, as the tables they were read from
  /// describe them, which is what a group table is told about its keys.
  SmallVector<std::shared_ptr<arrow::Field>> keyFields;

  /// The tables the unit pairs by key, in the order it probes them.
  SmallVector<const BuildSideTable *> joins;

  /// How many rows of each input a row above it reaches, negative where
  /// it reaches them all. A join's fullest bucket, which no data has to
  /// come near, so this bounds an answer rather than sizing one.
  SmallVector<int64_t> reach;

  /// The same, of the bucket a probing row meets on average: what the
  /// room for an answer is guessed from, `reach` being what it may grow
  /// to. Negative in the same places.
  SmallVector<int64_t> likelyReach;

  /// Of each input, whether a row above reaches one of its rows where
  /// none matches, and so one row at least, of an empty input too.
  SmallVector<bool> reachedUnmatched;
};

/// The most groups a launch can meet, which is its pairs, and negative
/// where there are more pairs than a count of rows holds.
///
/// A pairing too big to count is not a pairing too big to group. The
/// groups are the distinct keys and there are no more of them than the
/// rows that went in, so what a count running out says here is only that
/// it is not the thing deciding how big a table may get.
int64_t mostGroupsOf(const Launch &launch, const CompiledUnit &unit) {
  auto pairs = launch.pairedRows(unit.reach, unit.reachedUnmatched);
  return pairs.ok() ? *pairs : -1;
}

/// The room one launch's output buffers are given: enough rows for
/// whatever a unit may write there, running `launch` over `lanes` lanes.
/// Not for a unit that groups, whose buffers are a table and whose room
/// is its slots.
///
/// A lane that aggregates leaves one row and a lane with no rows leaves
/// none, so there are as many rows as the smaller of the lanes and the
/// rows that start one. Anything else passes rows through at most, since
/// nothing widens a launch past the pairs a join makes of it.
///
/// A launch covers every fragment of its share, which is what one set of
/// buffers across them means: the rows go on landing after one another.
arrow::Result<int64_t> outputCapacity(const CompiledUnit &unit, const Launch &launch,
                                      int64_t lanes) {
  // Never nothing: an aggregating unit leaves a row behind whether it saw
  // one or not, so a launch of no rows is still written to.
  if (unit.aggregation.aggregates)
    return std::max<int64_t>(std::min(lanes, launch.drivingRows()), 1);

  // A unit that passes its rows on writes one per pair, and how many
  // pairs there are is a question about the data rather than about its
  // shape: it is every probing row's own bucket added up, which nothing
  // here has read. So this is a guess — the bucket a probing row meets
  // on average — and a launch that outgrows it reports exactly how far,
  // which is what `runOverRoomEnough` then gives it.
  //
  // Sizing for `reach` instead would be sizing for a launch whose every
  // probing row carried the one hottest key of the build side. It is
  // what the pairs can be no more than, so it is where the growing
  // stops, but one skewed key in a table would otherwise charge every
  // query against it for a pairing none of them performs.
  ARROW_ASSIGN_OR_RAISE(int64_t guess, launch.pairedRows(unit.likelyReach, unit.reachedUnmatched));
  if (arrow::Result<int64_t> most = launch.pairedRows(unit.reach, unit.reachedUnmatched); most.ok())
    guess = std::min(guess, *most);
  return std::max<int64_t>(guess, 1);
}

/// The error a launch fails with for reporting `status`.
arrow::Status statusError(MeldStatus status) {
  if (status == meldStatusOverflow)
    return arrow::Status::Invalid(overflowError.str());
  return arrow::Status::ExecutionError("a compiled unit reported status ", status);
}

/// Runs one launch over room enough for what it turns out to hold, and
/// returns the rows it produced, wherever they are. `attempt` is the launch itself, given the
/// room for its output buffers and the probe limit of the table over them.
///
/// The one place a reported code is read, and the two kinds of room are
/// told apart by what a full one can say about itself. A unit that ran
/// out of rows counted every row it could not write, so there is nothing
/// to search for: the attempt after the first is the last. A table that
/// ran out of slots cannot say how many groups it would have held — it
/// could not put them anywhere to count them — so it is asked for a
/// bigger one until it fits, and how big is the table's own to say.
template <typename Attempt>
std::invoke_result_t<Attempt, int64_t, int64_t>
runOverRoomEnough(const CompiledUnit &unit, const Launch &launch, int64_t lanes, Target target,
                  Attempt attempt) {
  if (unit.aggregation.groups()) {
    const GroupTableAllocator *allocator = groupTableAllocatorFor(target, unit.groupTable);
    if (!allocator)
      return arrow::Status::NotImplemented(
          targetName(target).str(), " puts no group table of kind '", unit.groupTable.str(), "'");

    ARROW_ASSIGN_OR_RAISE(
        std::unique_ptr<GroupTableSizing> sizing,
        allocator->sizingFor({launch.drivingRows(), mostGroupsOf(launch, unit),
                              unit.groupTableSlots, unit.keyFields, unit.expectedGroups}));
    for (;;) {
      ARROW_ASSIGN_OR_RAISE(auto answered, attempt(sizing->slots(), sizing->probeLimit()));

      const auto *stopped = std::get_if<LaunchIncomplete>(&answered);
      if (!stopped)
        return std::move(answered);

      if (stopped->status != meldStatusGroupTableFull)
        return statusError(stopped->status);

      // Checked rather than relied upon: room that does not grow loops
      // for ever.
      if (!sizing->grow())
        return arrow::Status::ExecutionError("a group table of ", sizing->slots(),
                                             " slots had no room for the groups the launch met");
    }
  }

  ARROW_ASSIGN_OR_RAISE(int64_t capacity, outputCapacity(unit, launch, lanes));
  for (;;) {
    ARROW_ASSIGN_OR_RAISE(auto answered, attempt(capacity, /*probeLimit=*/0));

    const auto *stopped = std::get_if<LaunchIncomplete>(&answered);
    if (!stopped)
      return std::move(answered);

    if (stopped->status != meldStatusOutputFull)
      return statusError(stopped->status);

    if (stopped->roomNeeded <= capacity)
      return arrow::Status::ExecutionError("a compiled unit asked for room for ",
                                           stopped->roomNeeded, " rows, which it already had");
    capacity = stopped->roomNeeded;
  }
}

/// Runs a unit over one launch's fragments on this machine and returns the
/// rows it produced.
arrow::Result<LaunchAnswer> runLaunchOnCpu(const CompiledUnit &unit, const Launch &launch,
                                           const std::shared_ptr<arrow::Schema> &outputSchema) {
  auto descriptors = llvm::map_to_vector(
      unit.joins, [](const BuildSideTable *table) { return &table->descriptor(); });

  // One thread runs the whole of a launch, so it is the one lane there is.
  return runOverRoomEnough(
      unit, launch, /*lanes=*/1, Target::Cpu,
      [&](int64_t capacity, int64_t probeLimit) -> arrow::Result<LaunchAnswer> {
        GroupShape groups{static_cast<int32_t>(unit.aggregation.keys), probeLimit, unit.groupTable};
        ARROW_ASSIGN_OR_RAISE(CpuLaunchExecutor prepared,
                              CpuLaunchExecutor::prepareInputAndOutput(
                                  launch.fragments, launch.fragmentCounts, outputSchema, capacity,
                                  groups, unit.keyFields, descriptors));
        return prepared.run(unit.code, unit.literals);
      });
}

#if MELD_ENABLE_CUDA
/// Runs a unit over one launch's fragments on the card it was loaded onto
/// and returns the rows it produced. The fragments going over to the card
/// and their answer coming back is the whole of what this does that the
/// host does not. A `DeviceLaunchAnswer` is the answer left on the card.
template <typename Answer = LaunchAnswer>
arrow::Result<Answer> runLaunchOnGpu(const CompiledUnit &unit, const Launch &launch,
                                     const std::shared_ptr<arrow::Schema> &outputSchema) {
  // Enough lanes for the rows of every fragment, because one launch runs
  // all of them. Of the table the launch reads first: a lane is a row of
  // that one, and the pairs a join makes of it are the lane's to run.
  GpuLaunchShape shape = unit.gpuLaunchShape.resolve(launch.drivingRows());

  return runOverRoomEnough(
      unit, launch, shape.lanes(), Target::Gpu,
      [&](int64_t capacity, int64_t probeLimit) -> arrow::Result<Answer> {
        GroupShape groups{static_cast<int32_t>(unit.aggregation.keys), probeLimit, unit.groupTable};
        ARROW_ASSIGN_OR_RAISE(CudaLaunchExecutor prepared,
                              unit.device->prepareInputAndOutput(
                                  launch.fragments, launch.fragmentCounts, outputSchema, capacity,
                                  groups, unit.keyFields, unit.joins));
        if constexpr (std::is_same_v<Answer, DeviceLaunchAnswer>)
          return prepared.runForDeviceResult(unit.kernel, shape, unit.literals);
        else
          return prepared.runForHostResult(unit.kernel, shape, unit.literals);
      });
}
#endif

/// Runs `unit` over every launch, all of them at once. The launches are
/// independent — nothing is shared, and each writes only its own output
/// buffers — which is what lets them run side by side at all, and it is
/// how the launches were decided: a thread's share of the fragments on the
/// CPU, a device's on a GPU.
arrow::Result<std::vector<LaunchAnswer>>
dispatchLaunches(const CompiledUnit &unit, ArrayRef<Launch> launches,
                 const std::shared_ptr<arrow::Schema> &outputSchema) {
  llvm::DefaultThreadPool pool(llvm::hardware_concurrency(std::max<unsigned>(launches.size(), 1)));

  using LaunchResult = arrow::Result<LaunchAnswer>;
  std::vector<std::shared_future<LaunchResult>> pending;
  pending.reserve(launches.size());
  // By index, because what the task reads has to outlive the loop that
  // started it, and the launches themselves do: they are the caller's,
  // and every task is waited for below before this returns.
  for (size_t index = 0; index < launches.size(); ++index) {
    pending.push_back(pool.async([&, index]() -> LaunchResult {
      const Launch &launch = launches[index];
#if MELD_ENABLE_CUDA
      if (unit.device)
        return runLaunchOnGpu(unit, launch, outputSchema);
#endif
      return runLaunchOnCpu(unit, launch, outputSchema);
    }));
  }

  std::vector<LaunchAnswer> results;
  results.reserve(launches.size());
  for (auto &task : pending) {
    LaunchResult result = task.get();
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

  /// One literal buffer per unit. The plan's and not the code's: the
  /// code is shared with every plan that lowered to the same units, and
  /// what tells those plans apart is here.
  std::vector<LiteralBuffer> literals;
};

/// The `index`th unit of `plan`, wherever the plan was compiled to run
/// it, or nothing when the plan has no such unit.
FailureOr<CompiledUnit> compiledUnitOf(const CompiledPlan &plan, unsigned index,
                                       const Aggregation &aggregation, const RunOptions &options) {
  CompiledUnit unit;
  unit.aggregation = aggregation;
  unit.groupTableSlots = options.groupTableSlots;
  unit.expectedGroups = options.expectedGroups;
  if (index < plan.literals.size())
    unit.literals = plan.literals[index];

#if MELD_ENABLE_CUDA
  if (plan.gpuDevice) {
    unit.device = plan.gpuDevice.get();
    unit.kernel = executionUnitPrefix + std::to_string(index);
    unit.gpuLaunchShape = plan.gpuLaunchShape;
    return unit;
  }
#endif

  auto code = plan.engine->lookupUnit(index);
  if (failed(code))
    return failure();
  unit.code = *code;
  return unit;
}

/// Where one of an aggregation's columns is read from among the columns
/// its unit writes, which is not always a column for a column.
struct SourceColumn {
  /// The column of the unit the values come from.
  unsigned column;

  /// The column holding the count those values are to be divided by, or
  /// none when they are the answer as they stand. An average arrives as
  /// a sum and a count, because that is the only shape of it the launches
  /// can fold, and this is where the two become the one column the plan
  /// asked for.
  std::optional<unsigned> counts;
};

/// How a unit writes what an aggregation asked for: the columns it leaves
/// behind, how each of them folds, and where each of the aggregation's own
/// columns is read from among them.
struct UnitAggregation {
  Aggregation aggregation;

  /// The types of the unit's columns: the keys, then one or two per
  /// measure.
  SmallVector<Type> fieldTypes;

  /// One per column of the aggregation, keys first, as the plan counts
  /// them. Empty when the aggregation is nothing at all.
  SmallVector<SourceColumn> columns;

  /// Whether any of them is a quotient, which is the only reason the
  /// unit's columns are not the aggregation's.
  bool averages() const {
    return llvm::any_of(columns,
                        [](const SourceColumn &column) { return column.counts.has_value(); });
  }
};

FailureOr<UnitAggregation> unitAggregationOf(AggregateOp aggregateOp, SymbolTable &planSymbols) {
  UnitAggregation unit;
  if (!aggregateOp)
    return unit;

  unit.aggregation.aggregates = true;
  auto keysYield = cast<YieldOp>(aggregateOp.getKeys().front().getTerminator());
  unit.aggregation.keys = keysYield.getValues().size();

  // A key is a column of the unit and of the aggregation alike, and in the
  // same place: the group table keeps the keys first, which is the order
  // the aggregation names them in too.
  auto fieldTypes = aggregateOp.getResult().getType().getFieldTypes();
  for (auto [key, fieldType] : llvm::enumerate(fieldTypes.take_front(unit.aggregation.keys))) {
    unit.fieldTypes.push_back(fieldType);
    unit.columns.push_back({static_cast<unsigned>(key), std::nullopt});
  }

  auto measuresYield = cast<YieldOp>(aggregateOp.getMeasures().front().getTerminator());
  for (Value yielded : measuresYield.getValues()) {
    auto measureOp = cast<MeasureOp>(yielded.getDefiningOp());
    auto functionOp = planSymbols.lookup<FunctionOp>(measureOp.getCallee());
    if (!functionOp)
      return measureOp.emitError() << "callee is not declared in this plan";

    StringRef key = functionOp.getName();
    auto columns = measureColumnsOf(measureOp, key);
    if (failed(columns))
      return failure();

    // Every column folds as itself, which is what lets the launches be
    // folded at all; what makes two of them an average is the division
    // of the one by the other, and that waits for the answer.
    unit.columns.push_back({static_cast<unsigned>(unit.fieldTypes.size()), std::nullopt});
    for (const MeasureColumn &column : *columns) {
      const AggregateCombine *combining = aggregateCombineFor(column.fold);
      if (!combining)
        return measureOp.emitError() << "no combining for the aggregate function '" << key << "'";

      if (!column.holdsAnswer)
        unit.columns.back().counts = static_cast<unsigned>(unit.fieldTypes.size());
      unit.aggregation.measures.push_back(combining);
      unit.fieldTypes.push_back(column.fieldType);
    }
  }
  return unit;
}

/// The names the columns a unit writes go by, where the answer's columns
/// are read off them. Nothing reads these — the answer is assembled under
/// the root's own names — but a schema has to have them, so a column the
/// answer keeps borrows the name it has there, and one a projection drops
/// or that the unit was asked for on its own, such as the count under an
/// average, is named for where it sits.
SmallVector<std::string> unitColumnNames(ArrayRef<StringRef> answerNames,
                                         ArrayRef<SourceColumn> answerColumns, size_t columns) {
  SmallVector<std::string> names(columns);
  for (auto [answer, column] : llvm::enumerate(answerColumns))
    if (names[column.column].empty())
      names[column.column] = answerNames[answer].str();
  for (auto [column, name] : llvm::enumerate(names))
    if (name.empty())
      name = "column" + std::to_string(column);
  return names;
}

/// `rows` read as the answer under `schema`: `columns` says which of the
/// unit's columns each of the answer's comes from, and which of them are
/// quotients. Nothing moves but the pointers to the columns, bar an
/// average, which is the one column that has to be worked out here.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
readAnswer(const arrow::RecordBatch &rows, ArrayRef<SourceColumn> columns,
           const std::shared_ptr<arrow::Schema> &schema) {
  arrow::ArrayVector chosen;
  chosen.reserve(columns.size());
  for (auto [answer, column] : llvm::enumerate(columns)) {
    if (!column.counts) {
      chosen.push_back(rows.column(column.column));
      continue;
    }
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> averaged,
                          averageOf(*rows.column(column.column), *rows.column(*column.counts),
                                    *schema->field(answer)));
    chosen.push_back(std::move(averaged));
  }
  return arrow::RecordBatch::Make(schema, rows.num_rows(), std::move(chosen));
}

/// Which of a root's inputs a join's table is built over, and which of
/// that input's columns its rows are bucketed by.
struct BuildSide {
  unsigned input = 0;
  SmallVector<unsigned> keyColumns;
  uint64_t nullSafeKeys = 0;
};

/// Every one of `rootOp`'s build sides, in the order its unit probes them.
SmallVector<BuildSide> buildSidesOf(RootOp rootOp) {
  DenseMap<Operation *, unsigned> scanInputs;
  for (auto [input, scanOp] : llvm::enumerate(scansOf(rootOp)))
    scanInputs[scanOp] = input;

  return llvm::map_to_vector(equiJoinsOf(rootOp), [&](const EquiJoin &join) {
    return BuildSide{scanInputs.lookup(join.buildScan), join.buildColumns, join.nullSafeKeys};
  });
}

/// Of each of `rootOp`'s inputs, whether a row above reaches one of its
/// rows where none matches: on the right of a left, anti or mark join,
/// which answers such a row once.
SmallVector<bool> reachedUnmatchedOf(RootOp rootOp) {
  SmallVector<NamedTableOp> scans = scansOf(rootOp);
  SmallVector<bool> reached(scans.size(), false);
  rootOp.walk([&](JoinOp joinOp) {
    if (joinOp.getKind() == JoinKind::LeftSemi)
      return;
    for (NamedTableOp scanOp : scansOf(joinOp.getRight())) {
      auto at = llvm::find(scans, scanOp);
      if (at == scans.end())
        fatal("a join reads a scan its root does not");
      reached[at - scans.begin()] = true;
    }
  });
  return reached;
}

/// The tables a root's `meld.join`s read on their right.
struct JoinedTables {
  llvm::StringSet<> onRight;

  /// Those a mark join pairs by loops, which answers by the rows it reads
  /// rather than by a whole build side.
  llvm::StringSet<> markedByLoops;
};

JoinedTables joinedTablesOf(RootOp rootOp) {
  DenseSet<Operation *> byKey;
  for (const EquiJoin &join : equiJoinsOf(rootOp))
    byKey.insert(join.joinOp);

  JoinedTables joined;
  rootOp.walk([&](JoinOp joinOp) {
    bool markedByLoops = joinOp.getKind() == JoinKind::LeftMark && !byKey.contains(joinOp);
    for (NamedTableOp scanOp : scansOf(joinOp.getRight())) {
      std::string table = tableName(scanOp);
      joined.onRight.insert(table);
      if (markedByLoops)
        joined.markedByLoops.insert(table);
    }
  });
  return joined;
}

// What each root produces has to be read off the plan before compiling,
// because compiling replaces the plan with its code. What each root reads
// is in `inputs`, which the caller read off it for the same reason.
struct RootShape {
  /// Each table the root reads and the columns it reads of it, in the
  /// order a unit counts its inputs. A table is bound once for every scan
  /// that names it, so this is how one scan's reading of it is taken out
  /// of what covers them all.
  RootInput inputs;

  /// The columns the compiled unit writes, and so the ones a launch's
  /// running totals are combined in. They are the root's own, except
  /// where an aggregation stands under it: a unit writes the keys and
  /// the measures themselves, in the one order the group table and the
  /// combining know, and an average as the two columns that fold.
  std::shared_ptr<arrow::Schema> unitOutputSchema;

  /// The columns the root answers with, and how they are read off the
  /// unit's: `answerColumns` says which of the unit's columns each of
  /// the answer's comes from, reordered, dropped and repeated as the
  /// root asked, and which of them are an average's quotient. It is
  /// empty where the answer is the unit's columns as they stand, which
  /// is every root that neither chooses nor averages.
  std::shared_ptr<arrow::Schema> answerSchema;
  SmallVector<SourceColumn> answerColumns;

  /// What the root's launches leave behind for the runtime to fold
  /// together, or nothing much when the root does not aggregate.
  Aggregation aggregation;

  /// The column each of its keys reads, which is read off the plan here
  /// for the reason the rest of this is, and looked up in the tables
  /// bound to it once those are in hand.
  SmallVector<KeyColumn> keyColumns;

  /// The joins its unit pairs by key.
  SmallVector<BuildSide> joins;

  /// The columns of the answer that hold codes, which the strings they
  /// stand for are read for before the answer leaves. Empty where the
  /// root answers with no dictionary-encoded column.
  SmallVector<DecodedColumn> decodedColumns;

  /// The order the root's rows are answered in and the window of them it
  /// answers with, applied to the answer once every launch is in. Empty
  /// where the root asks for neither.
  Ordering ordering;

  std::string groupTable;

  JoinedTables joined;

  /// Of each input, whether a row above reaches one of its rows where
  /// none matches.
  SmallVector<bool> reachedUnmatched;
};

FailureOr<RootShape> rootShapeOf(RootOp rootOp, SymbolTable &planSymbols, const RootInput &input,
                                 const DictionaryMap &dictionaries,
                                 const GroupTableChooser &chooseGroupTable) {
  auto names = llvm::to_vector(rootOp.getNames().getAsValueRange<StringAttr>());
  auto answerSchema = toArrowSchema(rootOp.getRelationType(), names);
  if (!answerSchema.ok())
    return rootOp.emitError() << "the result has no Arrow schema: "
                              << answerSchema.status().message();

  AggregateAnswer answer = aggregateAnswerOf(rootOp);
  auto unit = unitAggregationOf(answer.aggregateOp, planSymbols);
  if (failed(unit))
    return failure();

  // The ordering sits above everything else the root does, so its keys are
  // columns of the answer and not of what any unit writes, and it is read
  // here for the same reason the rest of this is: the plan is gone once it
  // has been compiled.
  auto ordering = orderingOf(rootOrderingOf(rootOp).stages);
  if (failed(ordering))
    return failure();

  SmallVector<KeyColumn> keyColumns;
  if (answer.aggregateOp)
    keyColumns = llvm::map_to_vector(groupKeyColumnsOf(answer.aggregateOp), [](GroupKeyColumn key) {
      return key ? KeyColumn{tableName(key.table), key.column.str()} : KeyColumn{};
    });

  RootShape shape{input,
                  *answerSchema,
                  *answerSchema,
                  {},
                  std::move(unit->aggregation),
                  std::move(keyColumns),
                  buildSidesOf(rootOp),
                  decodedColumnsOf(rootOp.getRelationType(), dictionaries),
                  std::move(*ordering),
                  "",
                  joinedTablesOf(rootOp),
                  reachedUnmatchedOf(rootOp)};
  if (shape.aggregation.groups())
    shape.groupTable = chooseGroupTable(answer.aggregateOp).str();

  // Nothing to read differently when the unit's columns are already the
  // answer's: every root that does not aggregate, and an aggregating one
  // that neither chooses among its columns nor averages.
  if (answer.columns.empty() && !unit->averages())
    return shape;

  // Composed the way the two were decided: a projection chose among the
  // aggregation's columns, and each of those is read off the unit's. A
  // root with no projection above it chooses them all, in order.
  auto chosen = answer.columns;
  if (chosen.empty())
    chosen = llvm::to_vector(llvm::seq<unsigned>(0, unit->columns.size()));
  shape.answerColumns =
      llvm::map_to_vector(chosen, [&](unsigned column) { return unit->columns[column]; });

  // A unit writes what it worked out, which the answer is read off, so its
  // columns are the aggregation's rather than the root's.
  auto unitNames = unitColumnNames(names, shape.answerColumns, unit->fieldTypes.size());
  auto unitOutputSchema = toArrowSchema(
      RelationType::get(rootOp.getContext(), unit->fieldTypes),
      llvm::map_to_vector(unitNames, [](const std::string &name) { return StringRef(name); }));
  if (!unitOutputSchema.ok())
    return rootOp.emitError() << "the keys and measures have no Arrow schema: "
                              << unitOutputSchema.status().message();
  shape.unitOutputSchema = *unitOutputSchema;
  return shape;
}

FailureOr<std::vector<RootShape>> rootShapes(ModuleOp module, const PlanInputs &inputs,
                                             const DictionaryMap &dictionaries,
                                             const GroupTableChooser &chooseGroupTable) {
  std::vector<RootShape> shapes;
  for (PlanOp planOp : module.getOps<PlanOp>()) {
    SymbolTable planSymbols(planOp);
    for (RootOp rootOp : planOp.getBody().getOps<RootOp>()) {
      auto shape =
          rootShapeOf(rootOp, planSymbols, inputs[shapes.size()], dictionaries, chooseGroupTable);
      if (failed(shape))
        return failure();
      shapes.push_back(std::move(*shape));
    }
  }
  return shapes;
}

/// `cap` rounded down to whole chunks of every encoded column of `table`,
/// and to at least one of each, since a fragment of one starts at a chunk.
/// A table on the GPU is cut on a byte of its bitmaps too, which a card
/// can then read where they are.
int64_t alignedToChunks(const BoundTable &table, int64_t cap) {
  if (cap <= 0)
    return cap;
  int64_t chunkRows = table.onDevice() ? 8 : 1;
  for (const BoundColumn &column : table.columns)
    if (column.encoding)
      chunkRows = std::lcm(chunkRows, column.encoding->chunkRows);
  return std::max(cap / chunkRows, int64_t{1}) * chunkRows;
}

/// Puts the scheme of every encoded column a scan reads beside the plan, and
/// names it in the scan's `codec.schemes`. The bound tables decide which
/// columns are encoded, so whatever the plan said before is replaced.
LogicalResult bindSchemes(ModuleOp module, const llvm::StringMap<BoundTable> &tables) {
  MLIRContext *context = module.getContext();
  StringRef attrName = codec::CodecDialect::getSchemesAttrName();
  SmallVector<NamedTableOp> scans;
  module.walk([&](NamedTableOp scanOp) { scans.push_back(scanOp); });

  SymbolTable symbols(module);
  llvm::StringMap<FlatSymbolRefAttr> byScheme;
  for (NamedTableOp scanOp : scans) {
    scanOp->removeAttr(attrName);
    auto table = tables.find(tableName(scanOp));
    if (table == tables.end())
      continue;

    SmallVector<NamedAttribute> schemes;
    for (StringRef column : scanOp.getColumns().getAsValueRange<StringAttr>()) {
      const BoundColumn *bound = table->second.column(column);
      if (!bound || !bound->encoding)
        continue;

      const std::string &scheme = bound->encoding->scheme;
      FlatSymbolRefAttr &symbol = byScheme[scheme];
      if (!symbol) {
        Block parsed;
        if (failed(parseSourceString(scheme, &parsed, ParserConfig(context))))
          return failure();
        auto schemeOp = dyn_cast<codec::SchemeOp>(parsed.front());
        if (!schemeOp || parsed.getOperations().size() != 1)
          return scanOp.emitError() << "column '" << column << "' is bound encoded by '" << scheme
                                    << "', which is not one codec.scheme";
        schemeOp->remove();
        symbol = FlatSymbolRefAttr::get(symbols.insert(schemeOp));
      }
      schemes.push_back(NamedAttribute(StringAttr::get(context, column), symbol));
    }
    if (!schemes.empty())
      scanOp->setAttr(attrName, DictionaryAttr::get(context, schemes));
  }
  return success();
}

/// The rows each launch produced, as batches on the host.
std::vector<std::shared_ptr<arrow::RecordBatch>> batchesOf(std::vector<LaunchAnswer> answers) {
  std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
  for (LaunchAnswer &answer : answers)
    batches.push_back(std::get<std::shared_ptr<arrow::RecordBatch>>(std::move(answer)));
  return batches;
}

/// Folding, compacting and assembling the answer, on the host: everything
/// a root does once every launch is in.
arrow::Result<std::shared_ptr<arrow::Table>>
finishOnHost(const RootShape &shape, std::vector<std::shared_ptr<arrow::RecordBatch>> results) {
  if (shape.aggregation.aggregates) {
    // Each launch left rows of running totals behind, which is what kept
    // them independent: one row per group it met, and a launch that
    // groups by nothing meets the one group. Folding the rows a group
    // was left by different launches is the rest of the aggregate, and
    // small enough to do here — and there is nothing left of it at all
    // where one launch saw every fragment.
    ARROW_ASSIGN_OR_RAISE(auto combined,
                          combinePartials(results, shape.aggregation, shape.unitOutputSchema));
    results = {std::move(combined)};
  }

  // A launch every row of which was filtered out contributes nothing, and
  // an empty batch in the result is only noise.
  llvm::erase_if(results, [](const std::shared_ptr<arrow::RecordBatch> &rows) {
    return rows->num_rows() == 0;
  });

  // Where the root asked for its columns in an order of its own, or for
  // an average, this is the whole of what that costs. It is left until
  // here because a measure is not what it will answer with until the
  // launches have been folded together — least of all an average, which
  // is not even the column it will answer from — and a key is not where
  // it will answer from.
  if (!shape.answerColumns.empty())
    for (auto &rows : results) {
      ARROW_ASSIGN_OR_RAISE(rows, readAnswer(*rows, shape.answerColumns, shape.answerSchema));
    }

  ARROW_ASSIGN_OR_RAISE(auto result, arrow::Table::FromRecordBatches(shape.answerSchema, results));
  if (!shape.decodedColumns.empty()) {
    ARROW_ASSIGN_OR_RAISE(result, decodeAnswer(*result, shape.decodedColumns));
  }

  // Last of all, and over the answer's own columns: the rows have to be
  // every row the root answers with before any of them can be put in
  // order or counted off, and they are not that until the launches have
  // been folded and the columns read.
  if (!shape.ordering.empty()) {
    ARROW_ASSIGN_OR_RAISE(result, applyOrdering(result, shape.ordering));
  }
  return result;
}

/// The fragments of `input`, one of a root's inputs, read from the table
/// bound to it. Only the first input is cut finer than it arrived.
FailureOr<std::vector<Fragment>> fragmentsOfInput(Location loc, const ScanInput &input,
                                                  const llvm::StringMap<BoundTable> &tables,
                                                  bool first, const RunOptions &options) {
  auto table = tables.find(input.tableName);
  if (table == tables.end())
    fatal(Twine("no table bound to '") + input.tableName + "'");

  // One table is bound per name, and two scans may read different
  // columns of it, in different orders. The unit was compiled to read
  // the columns of each of its inputs in that input's order, so the
  // table it is given has to be that and nothing else. Nothing is
  // copied to do it: the columns picked out are the bound table's own,
  // which is also how the fragment caches recognise them across scans.
  BoundTable read =
      selectColumns(table->second, input.schema, Twine("table '") + input.tableName + "'");

  // Fragmenting a table finer only buys anything for the one that is
  // dealt out between the calls, which is the first. The others are
  // read whole by every call however they arrive, so they are left
  // as they came.
  int64_t cap = first ? alignedToChunks(read, options.chunkRows) : 0;
  auto fragments =
      HostFragmentCache::fragmentsOf(read, input.tableName, cap, options.deviceAllocator);
  if (!fragments.ok())
    return emitError(loc) << "could not read '" << input.tableName
                          << "' in fragments: " << fragments.status().message();

  // Only the first input is dealt out between the calls; every other
  // goes to each of them whole, so a call reads all of an inner table
  // however many fragments it came in. Turned away until that is shown
  // to hold wherever a call may run.
  if (!first && fragments->size() > 1)
    return emitError(loc) << "no support for reading '" << input.tableName << "' in "
                          << fragments->size()
                          << " fragments: a table a root reads after its first is read whole "
                             "by every call, which is only done for a single fragment";
  return std::move(*fragments);
}

/// Fails where `options` says a table a mark join of `shapes` pairs by
/// loops is one part of a build side: loops answer by the rows they read.
LogicalResult checkWholeBuildSides(Location loc, ArrayRef<RootShape> shapes,
                                   const RunOptions &options) {
  for (const auto &whole : options.wholeBuildSides) {
    StringRef table = whole.getKey();
    if (whole.second.holdsNullKeyRows && !whole.second.holdsRows)
      fatal(Twine("'") + table + "' is told to hold a row with a NULL key but no row");
    if (llvm::none_of(shapes,
                      [&](const RootShape &shape) { return shape.joined.onRight.contains(table); }))
      fatal(Twine("'") + table +
            "' is told to be one part of a build side, but no join reads it on its right");
    if (llvm::any_of(shapes, [&](const RootShape &shape) {
          return shape.joined.markedByLoops.contains(table);
        }))
      return emitError(loc) << "Meld pairs the rows of '" << table
                            << "' by loops, which do not answer by a whole build side";
  }
  return success();
}

/// The table of `side`, one of `shape`'s joins, over the `fragments` of
/// its input: on `device` where there is one and the keys are on it.
FailureOr<BuildSideTable> joinTableOf(Location loc, const RootShape &shape, const BuildSide &side,
                                      ArrayRef<Fragment> fragments, CudaDevice *device,
                                      const RunOptions &options) {
  auto read = llvm::map_to_vector(fragments, [](const Fragment &fragment) { return &fragment; });
  const arrow::Schema &schema = *shape.inputs[side.input].schema;
#if MELD_ENABLE_CUDA
  auto table = device ? device->buildJoinTable(read, schema, side.keyColumns, side.nullSafeKeys)
                      : BuildSideTable::buildOver(read, schema, side.keyColumns, side.nullSafeKeys);
#else
  (void)device;
  auto table = BuildSideTable::buildOver(read, schema, side.keyColumns, side.nullSafeKeys);
#endif
  if (!table.ok())
    return emitError(loc) << "could not build a join's table: " << table.status().message();
  auto whole = options.wholeBuildSides.find(shape.inputs[side.input].tableName);
  if (whole != options.wholeBuildSides.end())
    table->partOf(whole->second);
  return std::move(*table);
}

/// Prepares every root's unit and launches and hands them to `runRoot`,
/// which runs them and keeps what they answer with.
template <typename RunRoot>
LogicalResult forEachRoot(const CompiledPlan &compiledPlan, const std::vector<RootShape> &shapes,
                          ModuleOp module, const llvm::StringMap<BoundTable> &tables,
                          const RunOptions &options, RunRoot runRoot) {
  Location loc = module.getLoc();
  if (failed(checkWholeBuildSides(loc, shapes, options)))
    return failure();
  for (auto [index, shape] : llvm::enumerate(shapes)) {
    auto unit = compiledUnitOf(compiledPlan, index, shape.aggregation, options);
    if (failed(unit))
      return emitError(loc) << "the compiled plan has no unit " << index;
    unit->groupTable = shape.groupTable;
    unit->reachedUnmatched = shape.reachedUnmatched;

    // A group table is told the columns it is grouping as the tables
    // bound to the plan describe them, metadata and all, rather than as
    // the plan restated their types: what is true of a column is the
    // data's to say. Null for a key that reads no column, and for one
    // whose table was bound without it.
    for (const KeyColumn &key : shape.keyColumns) {
      const BoundColumn *column = nullptr;
      if (!key.table.empty()) {
        auto table = tables.find(key.table);
        if (table == tables.end())
          fatal(Twine("no table bound to '") + key.table + "'");
        column = table->second.column(key.column);
      }
      unit->keyFields.push_back(column ? column->field : nullptr);
    }

    std::vector<std::vector<Fragment>> inputs;
    for (const ScanInput &input : shape.inputs) {
      auto fragments = fragmentsOfInput(loc, input, tables, /*first=*/inputs.empty(), options);
      if (failed(fragments))
        return failure();
      inputs.push_back(std::move(*fragments));
    }

#if MELD_ENABLE_CUDA
    CudaDevice *device = unit->device;
#else
    CudaDevice *device = nullptr;
#endif

    // Built before any launch and read by all of them, unless they were
    // built before the run.
    std::vector<BuildSideTable> built;
    if (options.joinTables) {
      if (index >= options.joinTables->roots.size() ||
          options.joinTables->roots[index].size() != shape.joins.size())
        return emitError(loc) << "the join tables handed to the run were built for another plan";
      for (const BuildSideTable &table : options.joinTables->roots[index])
        unit->joins.push_back(&table);
    } else {
      for (const BuildSide &side : shape.joins) {
        auto table = joinTableOf(loc, shape, side, inputs[side.input], device, options);
        if (failed(table))
          return failure();
        built.push_back(std::move(*table));
      }
      // Addresses taken only once the vector has stopped growing.
      for (const BuildSideTable &table : built)
        unit->joins.push_back(&table);
    }

    for (auto [side, table] : llvm::zip_equal(shape.joins, unit->joins)) {
      if (table->onDevice() && !device)
        return emitError(loc) << "a join's table is on a GPU, which this run is not on";

      // A bucket of this table, not the input, is what sizes the answer:
      // the average one to start it at and the fullest one to grow it no
      // further than.
      unit->reach.resize(std::max<size_t>(unit->reach.size(), side.input + 1), -1);
      unit->reach[side.input] = table->mostInABucket();
      unit->likelyReach.resize(std::max<size_t>(unit->likelyReach.size(), side.input + 1), -1);
      unit->likelyReach[side.input] = table->rowsInAFilledBucket();
    }

    // The launches are independent, so they are the unit of parallelism:
    // each produces its own output rows, and the results concatenate
    // without any row moving twice. How many there are is where the two
    // targets part — a thread's share of the fragments on the CPU, a
    // device's on a GPU, whose parallelism is within a launch rather than
    // across them.
    auto launches = launchesOf(inputs, options.target,
                               /*devices=*/1, options.threads);
    if (failed(runRoot(shape, *unit, launches)))
      return failure();
  }
  return success();
}

/// The error a run failing with `status` reports.
InFlightDiagnostic runError(Location loc, const arrow::Status &status) {
  if (status.IsInvalid() && status.message() == overflowError)
    return emitError(loc) << overflowError;
  return emitError(loc) << "could not run the plan: " << status.message();
}

/// Runs a root's launches and finishes its answer on the host.
FailureOr<std::shared_ptr<arrow::Table>> answerOnHost(Location loc, const RootShape &shape,
                                                      const CompiledUnit &unit,
                                                      ArrayRef<Launch> launches) {
  auto results = dispatchLaunches(unit, launches, shape.unitOutputSchema);
  if (!results.ok())
    return runError(loc, results.status());

  auto finished = finishOnHost(shape, batchesOf(std::move(*results)));
  if (!finished.ok())
    return emitError(loc) << "could not assemble the result: " << finished.status().message();
  return std::move(*finished);
}

FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
runCompiledPlan(const CompiledPlan &compiledPlan, const std::vector<RootShape> &shapes,
                ModuleOp module, const llvm::StringMap<BoundTable> &tables,
                const RunOptions &options) {
  std::vector<std::shared_ptr<arrow::Table>> outputs;
  auto ran = forEachRoot(compiledPlan, shapes, module, tables, options,
                         [&](const RootShape &shape, const CompiledUnit &unit,
                             ArrayRef<Launch> launches) -> LogicalResult {
                           auto answer = answerOnHost(module.getLoc(), shape, unit, launches);
                           if (failed(answer))
                             return failure();
                           outputs.push_back(std::move(*answer));
                           return success();
                         });
  if (failed(ran))
    return failure();
  return outputs;
}

#if MELD_ENABLE_CUDA
/// Whether what a root answers with is worked out on the host from what its
/// launch leaves: a fold of the rows of running totals an ungrouped
/// aggregate leaves a lane apiece, an average, a choice of columns, a
/// decoding or an ordering.
bool finishedOnHost(const RootShape &shape) {
  return (shape.aggregation.aggregates && !shape.aggregation.groups()) ||
         !shape.answerColumns.empty() || !shape.decodedColumns.empty() || !shape.ordering.empty();
}

/// Runs a root's launch and leaves its answer on the card, finishing it on
/// the host first where it is finished there.
FailureOr<DeviceAnswer> answerOnDevice(Location loc, CudaDevice &device, const RootShape &shape,
                                       const CompiledUnit &unit, ArrayRef<Launch> launches) {
  if (finishedOnHost(shape) || launches.size() != 1) {
    auto answer = answerOnHost(loc, shape, unit, launches);
    if (failed(answer))
      return failure();
    auto copied = device.tableOnCard(**answer);
    if (!copied.ok())
      return emitError(loc) << "could not copy the result to the GPU: "
                            << copied.status().message();
    return DeviceAnswer{std::move(*copied), /*copiedOver=*/true};
  }

  auto answer = runLaunchOnGpu<DeviceLaunchAnswer>(unit, launches.front(), shape.unitOutputSchema);
  if (!answer.ok())
    return runError(loc, answer.status());
  return DeviceAnswer{std::get<BoundTable>(std::move(*answer)), /*copiedOver=*/false};
}
#endif

/// What a plan lowered to: its code, and the literal buffers that make the
/// code this plan's.
struct LoweredPlan {
  std::shared_ptr<JitEngine> engine;
  std::string ptx;
  std::vector<LiteralBuffer> literals;
};

/// The plans lowered so far, by what their lowering read. Lowering a plan
/// costs far more than running it over a batch, and a plan is run over
/// every batch of its query.
struct LoweredPlanCache {
  std::mutex mutex;
  llvm::StringMap<std::shared_ptr<const LoweredPlan>> byPlan;
};

llvm::ManagedStatic<LoweredPlanCache> loweredPlans;

/// Everything lowering `module` reads, or nothing for a plan with
/// dictionaries, which are not keyed.
std::optional<std::string> loweredPlanKey(ModuleOp module, const DictionaryMap &dictionaries,
                                          const RunOptions &options, StringRef architecture) {
  if (!dictionaries.empty())
    return std::nullopt;
  std::string key;
  llvm::raw_string_ostream stream(key);
  stream << targetName(options.target) << ' ' << architecture;
  // The runner in use can be changed, and how a unit's lanes are found is
  // in the code lowered for it.
  if (options.target == Target::Gpu)
    stream << ' ' << static_cast<int>(deviceRunner().unitLanes()) << ' '
           << static_cast<int>(options.groupFolds);
  stream << '\n';
  module.walk([&](AggregateOp aggregateOp) {
    stream << (options.chooseGroupTable ? options.chooseGroupTable(aggregateOp) : "-") << '\n';
  });
  if (options.planKey.empty()) {
    module.print(stream, OpPrintingFlags().assumeVerified());
    return key;
  }

  // The text says what the caller wrote, and the run has since put beside
  // it the scheme each encoded column is read through.
  stream << options.planKey;
  module.walk([&](NamedTableOp scanOp) {
    if (Attribute schemes = scanOp->getAttr(codec::CodecDialect::getSchemesAttrName()))
      stream << '\n' << schemes;
  });
  module.walk([&](codec::SchemeOp schemeOp) {
    stream << '\n';
    schemeOp->print(stream, OpPrintingFlags().assumeVerified());
  });
  return key;
}

FailureOr<std::shared_ptr<const LoweredPlan>> lowerPlan(ModuleOp module,
                                                        const DictionaryMap &dictionaries,
                                                        const RunOptions &options,
                                                        StringRef architecture) {
  auto key = loweredPlanKey(module, dictionaries, options, architecture);
  if (key) {
    std::lock_guard<std::mutex> held(loweredPlans->mutex);
    auto cached = loweredPlans->byPlan.find(*key);
    if (cached != loweredPlans->byPlan.end())
      return cached->second;
  }

  auto lowered = std::make_shared<LoweredPlan>();
  if (options.target == Target::Cpu) {
    auto compiled =
        JitEngine::compile(module, &dictionaries, /*optimise=*/3, options.chooseGroupTable);
    if (failed(compiled))
      return failure();
    lowered->engine = std::move(*compiled);
  } else {
#if MELD_ENABLE_CUDA
    auto ptx =
        compileToPtx(module, architecture, &dictionaries, /*optimise=*/3, options.chooseGroupTable,
                     deviceRunner().unitLanes(), options.groupFolds);
    if (failed(ptx))
      return failure();
    lowered->ptx = std::move(*ptx);
#else
    llvm_unreachable("an unavailable target was reported as available");
#endif
  }

  // After the lowering, which is what settles the slots. The code that
  // came back may have been compiled for another plan; this buffer is
  // what makes it this one's.
  lowered->literals = literalBuffersOf(module);

  if (!key)
    return std::shared_ptr<const LoweredPlan>(std::move(lowered));
  std::lock_guard<std::mutex> held(loweredPlans->mutex);
  return loweredPlans->byPlan.try_emplace(*key, std::move(lowered)).first->second;
}

FailureOr<CompiledPlan> compilePlan(ModuleOp module, const DictionaryMap &dictionaries,
                                    const RunOptions &options) {
  CompiledPlan compiledPlan;
  std::string architecture;
#if MELD_ENABLE_CUDA
  if (options.target == Target::Gpu) {
    auto opened = CudaDevice::open(options.device, options.deviceAllocator);
    if (!opened.ok())
      return emitError(module.getLoc()) << opened.status().message();
    compiledPlan.gpuDevice = std::move(*opened);
    compiledPlan.gpuLaunchShape = GpuLaunchShape{options.blockSize, options.gridSize};
    architecture = compiledPlan.gpuDevice->architecture();
  }
#endif

  auto lowered = lowerPlan(module, dictionaries, options, architecture);
  if (failed(lowered))
    return failure();
  compiledPlan.engine = (*lowered)->engine;
#if MELD_ENABLE_CUDA
  if (compiledPlan.gpuDevice) {
    if (arrow::Status status = compiledPlan.gpuDevice->load((*lowered)->ptx); !status.ok())
      return emitError(module.getLoc()) << status.message();
  }
#endif
  compiledPlan.literals = (*lowered)->literals;
  return compiledPlan;
}

} // namespace

FailureOr<PlanInputs> mlir::meld::planInputs(ModuleOp module) {
  PlanInputs inputs;

  for (PlanOp planOp : module.getOps<PlanOp>()) {
    for (RootOp rootOp : planOp.getBody().getOps<RootOp>()) {
      auto scans = scansOf(rootOp);
      if (scans.empty())
        return rootOp.emitError() << "the root does not read a table";

      RootInput root;
      for (NamedTableOp scanOp : scans) {
        auto columns = llvm::to_vector(scanOp.getColumns().getAsValueRange<StringAttr>());
        auto schema = toArrowSchema(scanOp.getResult().getType(), columns);
        if (!schema.ok())
          return scanOp.emitError()
                 << "the table has no Arrow schema: " << schema.status().message();

        root.push_back({tableName(scanOp), *schema});
      }
      inputs.push_back(std::move(root));
    }
  }
  return inputs;
}

llvm::StringSet<> mlir::meld::tablesJoinedOnRight(ModuleOp module) {
  llvm::StringSet<> tables;
  for (PlanOp planOp : module.getOps<PlanOp>())
    for (RootOp rootOp : planOp.getBody().getOps<RootOp>())
      for (const auto &table : joinedTablesOf(rootOp).onRight)
        tables.insert(table.getKey());
  return tables;
}

FailureOr<std::vector<TableInput>> mlir::meld::tablesToBind(const PlanInputs &inputs,
                                                            Location loc) {
  std::vector<TableInput> tableInputs;
  llvm::StringMap<size_t> byName;

  for (const RootInput &root : inputs) {
    for (const ScanInput &scan : root) {
      auto [found, isNew] = byName.try_emplace(scan.tableName, tableInputs.size());
      if (isNew) {
        tableInputs.push_back({scan.tableName, scan.schema});
        continue;
      }

      // Another scan of the same table. Its columns join the ones already
      // asked for, and a column both scans read is read once: the field is
      // the one already there, except that a scan reading it as nullable
      // makes it nullable for the reading, whatever the other promised.
      // Each scan's own promise is tested when it reads.
      arrow::FieldVector fields = tableInputs[found->second].schema->fields();
      for (const auto &wanted : scan.schema->fields()) {
        auto same = llvm::find_if(fields, [&](const std::shared_ptr<arrow::Field> &field) {
          return field->name() == wanted->name();
        });
        if (same == fields.end()) {
          fields.push_back(wanted);
          continue;
        }
        if (!(*same)->type()->Equals(*wanted->type()))
          return emitError(loc) << "two scans read column '" << wanted->name() << "' of table '"
                                << scan.tableName << "' at different types, "
                                << (*same)->type()->ToString() << " and "
                                << wanted->type()->ToString();
        if (wanted->nullable() && !(*same)->nullable())
          *same = (*same)->WithNullable(true);
      }
      tableInputs[found->second].schema = arrow::schema(std::move(fields));
    }
  }
  return tableInputs;
}

namespace {

/// What every run checks of its tables and sets up before it reads them.
LogicalResult prepareRun(ModuleOp module, const llvm::StringMap<BoundTable> &tables,
                         const RunOptions &options) {
  if (!isAvailable(options.target))
    return emitError(module.getLoc()) << "cannot run on the " << targetName(options.target)
                                      << " target: " << unavailableBecause(options.target);

  for (const auto &table : tables) {
    if (arrow::Status bound = checkBound(table.second); !bound.ok())
      return emitError(module.getLoc())
             << "table '" << table.first() << "' is not bound right: " << bound.message();
    // Turned away here, before the fragments are cut, since cutting one
    // on a card is work for a card.
    if (options.target != Target::Gpu && table.second.onDevice())
      return emitError(module.getLoc())
             << "the " << targetName(options.target) << " target reads no column on the GPU, "
             << "and table '" << table.first() << "' has one there";
  }

  // Before anything is read, because what the caches may hold decides what
  // this run has to copy.
  if (options.hostFragmentCacheBytes)
    HostFragmentCache::setBudget(*options.hostFragmentCacheBytes);
#if MELD_ENABLE_CUDA
  if (options.deviceFragmentCacheBytes)
    DeviceFragmentCache::setBudget(*options.deviceFragmentCacheBytes);
#endif
  return success();
}

} // namespace

FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
mlir::meld::runPlan(ModuleOp module, const PlanInputs &inputs,
                    const llvm::StringMap<BoundTable> &tables, const DictionaryMap &dictionaries,
                    const RunOptions &options) {
  if (failed(prepareRun(module, tables, options)))
    return failure();

  // cuDF is not another way of compiling the plan but another thing to
  // run it, so it takes the plan as it stands and none of what follows
  // applies to it.
#if MELD_ENABLE_CUDF
  if (options.target == Target::Cudf) {
    llvm::StringMap<std::shared_ptr<arrow::Table>> arrowTables;
    for (const auto &table : tables) {
      if (table.second.encoded())
        return emitError(module.getLoc()) << "cuDF reads no encoded column";
      auto converted = table.second.toArrow();
      if (!converted.ok())
        return emitError(module.getLoc()) << converted.status().message();
      arrowTables[table.first()] = *converted;
    }
    return runPlanWithCudf(module, arrowTables, dictionaries);
  }
#endif

  const auto shapes = rootShapes(module, inputs, dictionaries, options.chooseGroupTable);
  if (failed(shapes))
    return failure();

  if (failed(bindSchemes(module, tables)))
    return failure();

  const auto compiledPlan = compilePlan(module, dictionaries, options);
  if (failed(compiledPlan))
    return failure();

  return runCompiledPlan(*compiledPlan, *shapes, module, tables, options);
}

FailureOr<std::shared_ptr<const BuiltJoinTables>>
mlir::meld::buildJoinTables(ModuleOp module, const PlanInputs &inputs,
                            const llvm::StringMap<BoundTable> &tables,
                            const DictionaryMap &dictionaries, const RunOptions &options) {
  Location loc = module.getLoc();
  if (options.target == Target::Cudf)
    return emitError(loc) << "cuDF builds the tables of its own joins";
  if (failed(prepareRun(module, tables, options)))
    return failure();

  const auto shapes = rootShapes(module, inputs, dictionaries, options.chooseGroupTable);
  if (failed(shapes) || failed(checkWholeBuildSides(loc, *shapes, options)))
    return failure();

  auto built = std::make_shared<BuiltJoinTables>();
  CudaDevice *device = nullptr;
#if MELD_ENABLE_CUDA
  if (options.target == Target::Gpu) {
    auto opened = CudaDevice::open(options.device, options.deviceAllocator);
    if (!opened.ok())
      return emitError(loc) << opened.status().message();
    built->device = std::move(*opened);
    device = built->device.get();
  }
#endif

  for (const RootShape &shape : *shapes) {
    std::vector<BuildSideTable> &root = built->roots.emplace_back();
    for (const BuildSide &side : shape.joins) {
      auto fragments =
          fragmentsOfInput(loc, shape.inputs[side.input], tables, /*first=*/false, options);
      if (failed(fragments))
        return failure();
      auto table = joinTableOf(loc, shape, side, *fragments, device, options);
      if (failed(table))
        return failure();
      root.push_back(std::move(*table));
    }
  }
  return std::shared_ptr<const BuiltJoinTables>(std::move(built));
}

FailureOr<std::vector<DeviceAnswer>>
mlir::meld::runPlanForDeviceResult(ModuleOp module, const PlanInputs &inputs,
                                   const llvm::StringMap<BoundTable> &tables,
                                   const DictionaryMap &dictionaries, const RunOptions &options) {
  if (options.target != Target::Gpu)
    return emitError(module.getLoc()) << "an answer is left on the GPU by a run on the GPU target "
                                         "only, and this run is on the "
                                      << targetName(options.target) << " target";
  if (failed(prepareRun(module, tables, options)))
    return failure();

#if MELD_ENABLE_CUDA
  const auto shapes = rootShapes(module, inputs, dictionaries, options.chooseGroupTable);
  if (failed(shapes))
    return failure();

  if (failed(bindSchemes(module, tables)))
    return failure();

  const auto compiledPlan = compilePlan(module, dictionaries, options);
  if (failed(compiledPlan))
    return failure();

  std::vector<DeviceAnswer> answers;
  auto ran = forEachRoot(*compiledPlan, *shapes, module, tables, options,
                         [&](const RootShape &shape, const CompiledUnit &unit,
                             ArrayRef<Launch> launches) -> LogicalResult {
                           auto answer = answerOnDevice(module.getLoc(), *compiledPlan->gpuDevice,
                                                        shape, unit, launches);
                           if (failed(answer))
                             return failure();
                           answers.push_back(std::move(*answer));
                           return success();
                         });
  if (failed(ran))
    return failure();
  return answers;
#else
  llvm_unreachable("an unavailable target was reported as available");
#endif
}

FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
mlir::meld::runPlan(ModuleOp module, const PlanInputs &inputs,
                    const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables,
                    const DictionaryMap &dictionaries, const RunOptions &options) {
  llvm::StringMap<BoundTable> bound;
  for (const auto &table : tables) {
    auto converted = BoundTable::fromArrow(*table.second);
    if (!converted.ok())
      return emitError(module.getLoc())
             << "could not bind table '" << table.first() << "': " << converted.status().message();
    bound[table.first()] = std::move(*converted);
  }
  return runPlan(module, inputs, bound, dictionaries, options);
}
