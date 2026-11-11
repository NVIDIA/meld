//===- CpuLaunchExecutor.cpp - Running compiled units on a CPU --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/CpuLaunchExecutor.h"

#include "HashGroupTable.h"

#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/FragmentCache.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>

#include <vector>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// The buffers of one column, as an execution unit reads or writes them.
struct ColumnBuffers {
  void *values = nullptr;
  void *validity = nullptr;
};

/// A fragment column's buffers, which start at the fragment's first row.
/// An encoded column has no values pointer; its channels are added to
/// `channels`.
arrow::Result<ColumnBuffers> inputBuffers(const FragmentColumn &column,
                                          SmallVectorImpl<void *> &channels) {
  if (column.values.onDevice() || column.validity.onDevice() ||
      llvm::any_of(column.channels, [](const DataBuffer &channel) { return channel.onDevice(); }))
    return arrow::Status::NotImplemented("the cpu target reads no column on the GPU");

  for (const DataBuffer &channel : column.channels)
    channels.push_back(const_cast<void *>(channel.data));
  // A column with no bitmap has no NULLs, and a unit reads the absence as
  // exactly that.
  return ColumnBuffers{const_cast<void *>(column.values.data),
                       const_cast<void *>(column.validity.data)};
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

} // namespace

struct CpuLaunchExecutor::State {
  std::shared_ptr<arrow::Schema> outputSchema;

  /// The rows there is room for, which is the table's slots when the unit
  /// groups.
  int64_t capacity = 0;
  GroupShape groups;

  /// The output arrays, which are what the answer is made of. The inputs
  /// are the caller's, and outlive the call.
  std::vector<std::shared_ptr<arrow::ArrayData>> outputData;

  /// What a unit is handed: a fragment at a time, two pointers per column
  /// of it and the rows those columns run to, how many of the fragments
  /// each of the unit's inputs was given, and then the output columns
  /// with the group table after them when the unit groups.
  ///
  /// A fragment's own pointers are held where nothing moves them, because
  /// `inputPointers` points into them.
  std::vector<SmallVector<void *>> fragmentColumns;
  SmallVector<void *> inputPointers;
  SmallVector<int64_t> inputRows;
  SmallVector<int64_t> fragmentCounts;
  SmallVector<void *> outputPointers;

  /// Borrowed: whoever runs the plan owns the tables.
  SmallVector<const void *> joinPointers;

  /// The table over the output buffers, when the unit groups.
  std::unique_ptr<GroupTableStorage> groupTable;
  MeldStatus status = meldStatusOk;
};

CpuLaunchExecutor::CpuLaunchExecutor(std::unique_ptr<State> state) : state(std::move(state)) {}

CpuLaunchExecutor::CpuLaunchExecutor(CpuLaunchExecutor &&) noexcept = default;

CpuLaunchExecutor &CpuLaunchExecutor::operator=(CpuLaunchExecutor &&) noexcept = default;

CpuLaunchExecutor::~CpuLaunchExecutor() = default;

arrow::Result<CpuLaunchExecutor> CpuLaunchExecutor::prepareInputAndOutput(
    ArrayRef<const Fragment *> fragments, ArrayRef<int64_t> fragmentCounts,
    const std::shared_ptr<arrow::Schema> &outputSchema, int64_t outputCapacity, GroupShape groups,
    GroupKeyFields keyFields, ArrayRef<const MeldJoinTable *> joins) {
  auto prepared = std::make_unique<State>();
  prepared->outputSchema = outputSchema;
  prepared->capacity = outputCapacity;
  prepared->groups = groups;
  prepared->fragmentCounts = llvm::to_vector(fragmentCounts);
  for (const MeldJoinTable *join : joins)
    prepared->joinPointers.push_back(join);

  prepared->fragmentColumns.reserve(fragments.size());
  for (const auto &fragment : fragments) {
    SmallVector<ColumnBuffers> inputs;
    SmallVector<void *> channels;
    for (const FragmentColumn &column : fragment->columns) {
      ARROW_ASSIGN_OR_RAISE(ColumnBuffers buffers, inputBuffers(column, channels));
      inputs.push_back(buffers);
    }
    prepared->fragmentColumns.push_back(flatten(inputs));
    llvm::append_range(prepared->fragmentColumns.back(), channels);
    prepared->inputRows.push_back(fragment->rows);
  }
  // Taken after the last fragment is in, because growing the vector of them
  // would move the arrays these point at.
  for (auto &columns : prepared->fragmentColumns)
    prepared->inputPointers.push_back(columns.data());

  SmallVector<ColumnBuffers> outputs;
  for (const auto &field : outputSchema->fields()) {
    // Where this launch writes, which comes before anything a cache is
    // keeping for a later query, so it takes that room if there is no
    // other.
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ArrayData> data, makingRoom([&] {
                            return allocateColumn(*slotFieldOf(field), outputCapacity);
                          }));
    outputs.push_back(outputBuffers(*data));
    prepared->outputData.push_back(std::move(data));
  }
  prepared->outputPointers = flatten(outputs);

  if (groups.groups()) {
    const GroupTableAllocator *allocator = groupTableAllocatorFor(Target::Cpu, groups.tableKind);
    if (!allocator)
      return arrow::Status::NotImplemented("this machine's cores put no group table of kind '",
                                           groups.tableKind.str(), "'");

    // The launch writes the very buffers the answer is assembled from, so
    // both of these are the same columns.
    ARROW_ASSIGN_OR_RAISE(SmallVector<MeldColumn> columns, answerColumns(prepared->outputData));
    ARROW_ASSIGN_OR_RAISE(prepared->groupTable,
                          allocator->allocate(columns, prepared->outputData, groups, keyFields,
                                              outputCapacity,
                                              /*deviceMemory=*/nullptr));

    // What the columns cannot say about the table follows them, exactly
    // as on a card: the table's own pointers after the last column's
    // pair.
    llvm::append_range(prepared->outputPointers, prepared->groupTable->unitPointers());
  }

  return CpuLaunchExecutor(std::move(prepared));
}

arrow::Result<LaunchAnswer> CpuLaunchExecutor::run(ExecutionUnitFn code,
                                                   ArrayRef<uint8_t> literals) {
  int64_t written = 0;
  state->status = meldStatusOk;
  code(/*start=*/0, /*stride=*/1, state->fragmentCounts.data(), literals.data(),
       state->inputPointers.data(), state->inputRows.data(), state->joinPointers.data(),
       state->outputPointers.data(), &written, state->capacity, &state->status);

  if (state->status != meldStatusOk)
    return LaunchAnswer{LaunchIncomplete{state->status}};

  // The unit went on counting the rows it had nowhere to put, so what it
  // counted is the room to run it over instead of this.
  if (!state->groups.groups() && written > state->capacity)
    return LaunchAnswer{LaunchIncomplete{meldStatusOutputFull, written}};

  // Nothing about compacting a table depends on the plan, so it happens
  // here rather than being emitted into the unit to be done once per run
  // of it.
  if (state->groupTable) {
    ARROW_ASSIGN_OR_RAISE(written, state->groupTable->compact());
  }

  arrow::ArrayVector arrays;
  for (auto [field, slots] : llvm::zip_equal(state->outputSchema->fields(), state->outputData)) {
    std::shared_ptr<arrow::ArrayData> data = slots;
    if (holdsStringKeys(*data->type)) {
      ARROW_ASSIGN_OR_RAISE(data, gatherStringKeys(*data, written, field->type()));
    }
    data->length = written;
    data->null_count = arrow::kUnknownNullCount;
    arrays.push_back(arrow::MakeArray(data));
  }
  return LaunchAnswer{arrow::RecordBatch::Make(state->outputSchema, written, std::move(arrays))};
}
