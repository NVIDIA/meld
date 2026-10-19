//===- HostGroupTable.cpp - A group table over Arrow buffers ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "HostGroupTable.h"

#include "meld/Execution/FragmentCache.h"

using namespace mlir;
using namespace mlir::meld;

arrow::Result<std::unique_ptr<HostGroupTable>>
HostGroupTable::over(llvm::ArrayRef<MeldColumn> columns, GroupShape groups, int64_t slots) {
  // One bit per slot, because nothing here shares a table with anybody: a
  // CPU launch has its own, and a launch on a card is over by the time
  // this goes over the copies.
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> claims,
                        makingRoom([&] { return arrow::AllocateEmptyBitmap(slots); }));
  return std::unique_ptr<HostGroupTable>(
      new HostGroupTable(columns, std::move(claims), groups, slots));
}

HostGroupTable::HostGroupTable(llvm::ArrayRef<MeldColumn> columns,
                               std::shared_ptr<arrow::Buffer> claims, GroupShape groups,
                               int64_t slots)
    : columns_(columns), claims_(std::move(claims)), table_{columns_.data(),
                                                            static_cast<int32_t>(columns_.size()),
                                                            groups.keyColumns,
                                                            claims_->mutable_data(),
                                                            slots,
                                                            groups.probeSlots(slots)},
      unitPointers_{&table_} {}

namespace {

class HostHashTable : public GroupTableAllocator {
public:
  StringRef name() const override { return "hash"; }

  arrow::Result<std::unique_ptr<GroupTableStorage>>
  allocate(ArrayRef<MeldColumn> columns, ArrayRef<std::shared_ptr<arrow::ArrayData>>,
           GroupShape groups, int64_t slots) const override {
    // The answer is assembled from the very buffers the launch wrote, so
    // there is nothing here to tell them apart.
    ARROW_ASSIGN_OR_RAISE(std::unique_ptr<HostGroupTable> table,
                          HostGroupTable::over(columns, groups, slots));
    return std::unique_ptr<GroupTableStorage>(std::move(table));
  }
};

} // namespace

const GroupTableAllocator *mlir::meld::hostGroupTable() {
  static const HostHashTable hash;
  return &hash;
}
