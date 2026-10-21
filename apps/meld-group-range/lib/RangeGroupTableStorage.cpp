//===- RangeGroupTableStorage.cpp - Where the slots are ---------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "RangeTable.h"

#include "meldgrouprange/RangeGroupTable.h"

#include "meld/Execution/GroupTableStorage.h"

#include <memory>
#include <optional>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// A table over one launch's output buffers. Held still, because what the
/// unit is handed is a pointer into it.
class RangeTableStorage : public GroupTableStorage {
public:
  static arrow::Result<std::unique_ptr<RangeTableStorage>> over(ArrayRef<MeldColumn> columns,
                                                                GroupShape groups, int64_t slots) {
    // One bit per slot. Nothing shares this table: a CPU launch has its own.
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> claims, arrow::AllocateEmptyBitmap(slots));
    return std::unique_ptr<RangeTableStorage>(
        new RangeTableStorage(columns, std::move(claims), groups, slots));
  }

  ArrayRef<void *> unitPointers() const override { return unitPointers_; }

  /// The slots a key could have landed in are every slot, and only some of
  /// them hold a group, so the answer's rows are squeezed together the same
  /// way a hash table's are. Meld's own function does it, from the
  /// `MeldGroupTable` this keeps for the purpose.
  arrow::Result<int64_t> compact() override { return compactGroupTable(table_); }

private:
  RangeTableStorage(ArrayRef<MeldColumn> columns, std::shared_ptr<arrow::Buffer> claims,
                    GroupShape groups, int64_t slots)
      : columns_(columns), claims_(std::move(claims)), table_{columns_.data(),
                                                              static_cast<int32_t>(columns_.size()),
                                                              groups.keyColumns,
                                                              claims_->mutable_data(),
                                                              slots,
                                                              /*probeLimit=*/0},
        unitPointers_{&table_} {}

  SmallVector<MeldColumn> columns_;
  std::shared_ptr<arrow::Buffer> claims_;
  MeldGroupTable table_;
  SmallVector<void *, 1> unitPointers_;
};

/// The range says how many slots there are, so there is nothing to guess
/// and nothing to grow into: a key outside the range is a key this table
/// was the wrong choice for, and a wider one would not be this table.
class RangeSizing : public GroupTableSizing {
public:
  explicit RangeSizing(int64_t slots) : slots_(slots) {}

  int64_t slots() const override { return slots_; }
  int64_t probeLimit() const override { return 0; }
  bool grow() override { return false; }

private:
  int64_t slots_;
};

class RangeAllocator : public GroupTableAllocator {
public:
  explicit RangeAllocator(int64_t slots) : slots_(slots) {}

  StringRef name() const override { return rangeGroupTableKind; }

  /// What the launch is up against says nothing here. How many groups there
  /// can be is how many keys the range holds, which was known before the
  /// query.
  std::unique_ptr<GroupTableSizing> sizingFor(const GroupTableDemand &) const override {
    return std::make_unique<RangeSizing>(slots_);
  }

  arrow::Result<std::unique_ptr<GroupTableStorage>>
  allocate(ArrayRef<MeldColumn> columns, ArrayRef<std::shared_ptr<arrow::ArrayData>>,
           GroupShape groups, int64_t slots) const override {
    // The answer is assembled from the very buffers the launch wrote, so
    // the second set of columns says nothing this one does not.
    ARROW_ASSIGN_OR_RAISE(std::unique_ptr<RangeTableStorage> table,
                          RangeTableStorage::over(columns, groups, slots));
    return std::unique_ptr<GroupTableStorage>(std::move(table));
  }

private:
  int64_t slots_;
};

} // namespace

void mlir::meld::registerRangeGroupTableStorage(int64_t, int64_t slots) {
  // Never torn down, Meld holding the pointer for as long as the process
  // runs, and settable twice so that a program may change the range.
  static std::optional<RangeAllocator> allocator;
  allocator.emplace(slots);
  registerGroupTableAllocator(Target::Cpu, &*allocator);
}
