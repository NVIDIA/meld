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
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <type_traits>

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

/// Runs a unit over one chunk on this machine and returns the rows it
/// produced. A unit that groups reads its output buffers as a hash table,
/// so it is given more room in them than the rows it will answer with.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
runChunkOnCpu(const CompiledUnit &unit, const arrow::RecordBatch &chunk,
              const std::shared_ptr<arrow::Schema> &outputSchema) {
  const Aggregation &aggregation = unit.aggregation;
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
      std::optional<int32_t> bytes = valueBytesOf(*field->type());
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

  // What the columns cannot say about the table follows them. Which slots
  // are taken is a bitmap, because a chunk has its table to itself: it
  // arrives cleared, which is an empty table.
  std::shared_ptr<arrow::Buffer> claims;
  MeldGroupTable groupTable{};
  if (grouped) {
    ARROW_ASSIGN_OR_RAISE(claims, arrow::AllocateEmptyBitmap(slots));
    groupTable =
        MeldGroupTable{outputColumns.data(), static_cast<int32_t>(outputColumns.size()),
                       static_cast<int32_t>(aggregation.keys), claims->mutable_data(), slots};
    outputPointers.push_back(&groupTable);
  }

  int64_t written = 0;
  unit.code(/*start=*/0, /*stride=*/1, rows, inputPointers.data(), outputPointers.data(), &written);

  // A table is sparse by construction and the rows a chunk answers with
  // have to be next to each other, so the groups are squeezed down to the
  // front of the columns. It is the same call for either target — a
  // launch's table is compacted here too, once it is back — and nothing
  // about it depends on the plan, so it is made here rather than emitted
  // into the unit to be made once per run of it.
  if (grouped)
    written = meld_group_compact(&groupTable);

  arrow::ArrayVector arrays;
  for (std::shared_ptr<arrow::ArrayData> &data : outputData) {
    data->length = written;
    data->null_count = arrow::kUnknownNullCount;
    arrays.push_back(arrow::MakeArray(data));
  }
  return arrow::RecordBatch::Make(outputSchema, written, std::move(arrays));
}

#if MELD_ENABLE_CUDA
/// Runs a unit over one chunk on the card it was loaded onto and returns
/// the rows it produced.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
runChunkOnGpu(const CompiledUnit &unit, const arrow::RecordBatch &chunk,
              const std::shared_ptr<arrow::Schema> &outputSchema) {
  const Aggregation &aggregation = unit.aggregation;
  int64_t rows = chunk.num_rows();
  GpuLaunchShape shape = unit.gpuLaunchShape.resolve(rows);
  GroupShape groups{static_cast<int32_t>(aggregation.keys)};

  // A lane that aggregates leaves one row and a lane with no rows leaves
  // none, so there are as many rows as the smaller of the two. Anything
  // else passes rows through at most. A unit that groups shares one table
  // between all the lanes instead, and its room is the table's slots
  // rather than a row per lane.
  int64_t capacity = groups.groups()          ? groupTableCapacity(rows)
                     : aggregation.aggregates ? std::min<int64_t>(shape.lanes(), rows)
                                              : rows;
  return unit.device->run(unit.kernel, chunk, outputSchema, std::max<int64_t>(capacity, 1), shape,
                          groups);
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

/// A group's keys as the merge holds them: the bits of one key column to
/// a word, and after those the words saying which of the keys are NULL.
/// Every key is of a fixed width and none is wider than a word, so
/// nothing is lost, and what the merge does with a key — tell it from
/// another and keep it until it is written back out — needs nothing more
/// than the bits. What the bits cannot say is NULL, which is a group of
/// its own and none of the values a column can hold.
using GroupKey = std::vector<uint64_t>;

/// How one key column is read and written that way. Which it is depends
/// on the column's type and not on the row, so it is settled once for a
/// column rather than asked again at every row.
struct KeyCodec {
  uint64_t (*read)(const arrow::Array &array, int64_t row);
  void (*write)(arrow::ArrayData &data, int64_t row, uint64_t word);
};

template <typename CType> KeyCodec codecFor() {
  return KeyCodec{[](const arrow::Array &array, int64_t row) -> uint64_t {
                    CType value = array.data()->template GetValues<CType>(1)[row];
                    uint64_t word = 0;
                    std::memcpy(&word, &value, sizeof(CType));
                    return word;
                  },
                  [](arrow::ArrayData &data, int64_t row, uint64_t word) {
                    CType value;
                    std::memcpy(&value, &word, sizeof(CType));
                    data.template GetMutableValues<CType>(1)[row] = value;
                  }};
}

std::optional<KeyCodec> keyCodecOf(const arrow::DataType &type) {
  switch (type.id()) {
  case arrow::Type::BOOL:
    // A boolean column is a bitmap rather than an array of elements, so
    // it is the one that cannot be read as the bytes it is made of.
    return KeyCodec{[](const arrow::Array &array, int64_t row) -> uint64_t {
                      return static_cast<const arrow::BooleanArray &>(array).Value(row) ? 1 : 0;
                    },
                    [](arrow::ArrayData &data, int64_t row, uint64_t word) {
                      arrow::bit_util::SetBitTo(data.GetMutableValues<uint8_t>(1, 0), row,
                                                word != 0);
                    }};
  case arrow::Type::INT8:
    return codecFor<int8_t>();
  case arrow::Type::INT16:
    return codecFor<int16_t>();
  case arrow::Type::INT32:
  case arrow::Type::DATE32:
    return codecFor<int32_t>();
  case arrow::Type::INT64:
  case arrow::Type::TIMESTAMP:
    return codecFor<int64_t>();
  case arrow::Type::FLOAT:
    return codecFor<float>();
  case arrow::Type::DOUBLE:
    return codecFor<double>();
  default:
    return std::nullopt;
  }
}

/// The groups the chunks between them found: which one every row of every
/// partial belongs to, and what the groups are.
struct Groups {
  /// One entry per partial, holding a group number per row of it.
  std::vector<std::vector<int64_t>> chunkGroupRows;

  /// The keys of each group, in the order the groups are to be answered
  /// in. Empty when the aggregation groups by nothing, which is one group
  /// with no keys to tell it by.
  std::vector<GroupKey> keys;

  /// How many of them are keys rather than the NULL flags after them.
  unsigned keyColumns = 0;

  int64_t count = 1;

  /// Whether the group's key in `column` is NULL.
  bool isNull(int64_t group, unsigned column) const {
    return (keys[group][keyColumns + column / 64] >> (column % 64)) & 1;
  }
};

/// Gathers the rows the chunks left behind into the groups they belong
/// to. A chunk answered for every group it met, so two chunks that met
/// the same group each left a row for it, and the rows of a group are
/// what is folded together below.
arrow::Result<Groups> reduceChunkGroups(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials,
                                        unsigned keyColumns, const arrow::Schema &schema) {
  Groups groups;

  // Grouping by nothing is one group, and it is a group even when no row
  // fell into it: a count of no rows is zero and a total of none is NULL,
  // which is still an answer and still a row.
  if (keyColumns == 0) {
    for (const std::shared_ptr<arrow::RecordBatch> &partial : partials)
      groups.chunkGroupRows.emplace_back(partial->num_rows(), 0);
    return groups;
  }

  SmallVector<KeyCodec> codecs;
  for (unsigned column = 0; column < keyColumns; ++column) {
    const arrow::Field &field = *schema.field(column);
    std::optional<KeyCodec> codec = keyCodecOf(*field.type());
    if (!codec)
      return arrow::Status::NotImplemented("no combining for a group key of type ",
                                           field.type()->ToString());
    codecs.push_back(*codec);
  }

  // Ordered by the keys themselves, which is not an order anything asked
  // for but is the same one however the input was chunked. Held the other
  // way, by the order the chunks happened to meet the groups in, the
  // answer would come out in a different order for a different number of
  // chunks, and be the same answer only if nobody read the rows in order.
  //
  // TODO(asuhan): replace this implementation with in-place reduction on
  //               the group buffers, it's too slow for high-cardinality.
  unsigned maskWords = (keyColumns + 63) / 64;
  std::map<GroupKey, int64_t> byKey;
  for (const std::shared_ptr<arrow::RecordBatch> &partial : partials) {
    std::vector<int64_t> rows(partial->num_rows());
    for (int64_t row = 0; row < partial->num_rows(); ++row) {
      GroupKey key(keyColumns + maskWords);
      for (unsigned column = 0; column < keyColumns; ++column) {
        // Beside a NULL is whatever the chunk's key column happened to
        // hold, which is not the same thing in every chunk, so the group
        // is told by the flag alone and the payload is put aside.
        if (partial->column(column)->IsNull(row))
          key[keyColumns + column / 64] |= uint64_t{1} << (column % 64);
        else
          key[column] = codecs[column].read(*partial->column(column), row);
      }
      rows[row] = byKey.try_emplace(key, static_cast<int64_t>(byKey.size())).first->second;
    }
    groups.chunkGroupRows.push_back(std::move(rows));
  }

  // The numbers handed out above are in the order the groups turned up,
  // which is not the order they are answered in, so they are renumbered
  // once the last of them is known.
  std::vector<int64_t> answerOf(byKey.size());
  groups.keys.resize(byKey.size());
  int64_t next = 0;
  for (const auto &[key, met] : byKey) {
    answerOf[met] = next;
    groups.keys[next++] = key;
  }
  for (std::vector<int64_t> &rows : groups.chunkGroupRows)
    for (int64_t &group : rows)
      group = answerOf[group];

  groups.keyColumns = keyColumns;
  groups.count = static_cast<int64_t>(byKey.size());
  return groups;
}

/// One of the columns the groups are told apart by, as the answer holds
/// it: the key of every group, in order.
arrow::Result<std::shared_ptr<arrow::Array>> keyColumn(const Groups &groups, unsigned column,
                                                       const arrow::Field &field) {
  // Whatever read the keys can write them, and it has already been asked
  // for once, so this is a type the codec knows.
  KeyCodec codec = *keyCodecOf(*field.type());

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ArrayData> data,
                        allocateOutput(field, groups.count));
  for (int64_t row = 0; row < groups.count; ++row) {
    codec.write(*data, row, groups.keys[row][column]);
    if (field.nullable() && !groups.isNull(row, column))
      arrow::bit_util::SetBit(data->buffers[0]->mutable_data(), row);
  }
  return arrow::MakeArray(data);
}

/// Folds one column of the running totals the chunks left behind into the
/// value each group answers with. Propagates NaN and negative zero.
template <typename CType> CType compareNanPropagating(CType running, CType value, bool isMin) {
  if constexpr (std::is_floating_point_v<CType>) {
    if (std::isnan(running) || std::isnan(value))
      return std::numeric_limits<CType>::quiet_NaN();
    if (running == 0 && value == 0)
      return std::signbit(running) == isMin ? running : value;
  }
  bool below = value < running;
  return below == isMin ? value : running;
}

template <typename ArrowType>
arrow::Result<std::shared_ptr<arrow::Array>>
combineColumn(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials, int column,
              AggregateKind kind, const arrow::Field &field, const Groups &groups) {
  using CType = typename ArrowType::c_type;

  std::vector<CType> running(groups.count, CType{});
  // A byte a group rather than a bit, because the flag is read and written
  // a group at a time in no order, which a bitmap pays for in masking and
  // in a read before every write.
  std::vector<char> seen(groups.count, 0);
  for (auto [partial, rows] : llvm::zip_equal(partials, groups.chunkGroupRows)) {
    const auto &values =
        static_cast<const arrow::NumericArray<ArrowType> &>(*partial->column(column));
    for (int64_t row = 0; row < values.length(); ++row) {
      // A chunk that saw no rows left a NULL behind, and a NULL is not a
      // value: it moves neither the running total nor the flag.
      if (values.IsNull(row))
        continue;

      int64_t group = rows[row];
      CType value = values.Value(row);
      if (!seen[group]) {
        running[group] = value;
        seen[group] = 1;
        continue;
      }
      switch (kind) {
      // Combining is not repeating: a count of counts is their sum.
      case AggregateKind::Count:
      case AggregateKind::Sum:
        running[group] += value;
        break;
      case AggregateKind::Min:
        running[group] = compareNanPropagating(running[group], value, /*isMin=*/true);
        break;
      case AggregateKind::Max:
        running[group] = compareNanPropagating(running[group], value, /*isMin=*/false);
        break;
      }
    }
  }

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ArrayData> data,
                        allocateOutput(field, groups.count));
  for (int64_t row = 0; row < groups.count; ++row) {
    // Nothing seen leaves the zero a count of no rows answers with; a
    // SUM, MIN or MAX of no rows says so with its validity bit instead.
    data->GetMutableValues<CType>(1)[row] = running[row];
    if (field.nullable() && seen[row])
      arrow::bit_util::SetBit(data->buffers[0]->mutable_data(), row);
  }
  return arrow::MakeArray(data);
}

arrow::Result<std::shared_ptr<arrow::Array>>
combineColumnOf(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials, int column,
                AggregateKind kind, const arrow::Field &field, const Groups &groups) {
  switch (field.type()->id()) {
  case arrow::Type::INT8:
    return combineColumn<arrow::Int8Type>(partials, column, kind, field, groups);
  case arrow::Type::INT16:
    return combineColumn<arrow::Int16Type>(partials, column, kind, field, groups);
  case arrow::Type::INT32:
    return combineColumn<arrow::Int32Type>(partials, column, kind, field, groups);
  case arrow::Type::INT64:
    return combineColumn<arrow::Int64Type>(partials, column, kind, field, groups);
  case arrow::Type::FLOAT:
    return combineColumn<arrow::FloatType>(partials, column, kind, field, groups);
  case arrow::Type::DOUBLE:
    return combineColumn<arrow::DoubleType>(partials, column, kind, field, groups);
  case arrow::Type::DATE32:
    return combineColumn<arrow::Date32Type>(partials, column, kind, field, groups);
  case arrow::Type::TIMESTAMP:
    return combineColumn<arrow::TimestampType>(partials, column, kind, field, groups);
  default:
    return arrow::Status::NotImplemented("no combining for ", field.type()->ToString());
  }
}

/// Folds the rows the chunks left behind into the one row each group is
/// owed, which is what makes the answer the same however the input was
/// chunked. No rows at all is still an answer when there is nothing to
/// group by, and this is where it comes from: a total of nothing is NULL,
/// a count of nothing is zero.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
combinePartials(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials,
                const Aggregation &aggregation, const std::shared_ptr<arrow::Schema> &schema) {
  ARROW_ASSIGN_OR_RAISE(Groups groups, reduceChunkGroups(partials, aggregation.keys, *schema));

  arrow::ArrayVector columns;
  columns.reserve(aggregation.keys + aggregation.measures.size());
  for (unsigned key = 0; key < aggregation.keys; ++key) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> built,
                          keyColumn(groups, key, *schema->field(key)));
    columns.push_back(std::move(built));
  }
  for (auto [measure, kind] : llvm::enumerate(aggregation.measures)) {
    int column = static_cast<int>(aggregation.keys + measure);
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> combined,
                          combineColumnOf(partials, column, kind, *schema->field(column), groups));
    columns.push_back(std::move(combined));
  }
  return arrow::RecordBatch::Make(schema, groups.count, std::move(columns));
}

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

FailureOr<SmallVector<RootShape>> rootShapes(ModuleOp module, const PlanInputs &inputs) {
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
        dispatchChunks(*unit, *chunks, shape.outputSchema, chunkThreads);
    if (!results.ok())
      return emitError(loc) << "could not run the plan: " << results.status().message();

    if (shape.aggregation.aggregates) {
      // Each chunk left rows of running totals behind, which is what kept
      // them independent: one row per group it met, and a chunk that
      // groups by nothing meets the one group. Folding the rows a group
      // was left by different chunks is the rest of the aggregate, and
      // small enough to do here.
      arrow::Result<std::shared_ptr<arrow::RecordBatch>> combined =
          combinePartials(*results, shape.aggregation, shape.outputSchema);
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
