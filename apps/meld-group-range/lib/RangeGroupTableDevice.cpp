//===- RangeGroupTableDevice.cpp - The same table, on a card ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The emitted half is the same code whichever machine runs it, so what is
// different here is only where the table is: memory on the card rather
// than memory in this process, and the groups read back before they are
// squeezed into rows.
//
//===----------------------------------------------------------------------===//

#include "RangeMetadata.h"
#include "RangeTable.h"

#include "meldgrouprange/RangeGroupTable.h"

#include "meld/Execution/DeviceMemory.h"
#include "meld/Execution/GroupTableStorage.h"

#include <memory>
#include <vector>

using namespace mlir;
using namespace mlir::meld;

namespace {

class RangeTableOnDevice : public GroupTableStorage {
public:
  static arrow::Result<std::unique_ptr<RangeTableOnDevice>>
  over(ArrayRef<MeldColumn> columns, ArrayRef<std::shared_ptr<arrow::ArrayData>> answer,
       GroupShape groups, int64_t low, int64_t slots, DeviceAllocator &memory) {
    auto table = std::unique_ptr<RangeTableOnDevice>(new RangeTableOnDevice);
    table->slots_ = slots;
    table->groups_ = groups;
    table->answer_.assign(answer.begin(), answer.end());

    // A word per slot rather than a bit: every lane of the launch reaches
    // into the one table, and a slot there is taken with a single atomic.
    ARROW_ASSIGN_OR_RAISE(
        table->claims_,
        DeviceMemory::zeroed(slots * static_cast<int64_t>(sizeof(MeldSlotClaim)), memory));
    ARROW_ASSIGN_OR_RAISE(
        table->columns_,
        DeviceMemory::copyOf(columns.data(),
                             static_cast<int64_t>(columns.size() * sizeof(MeldColumn)), memory));

    MeldGroupTable described{reinterpret_cast<const MeldColumn *>(table->columns_.address()),
                             static_cast<int32_t>(columns.size()),
                             groups.keyColumns,
                             reinterpret_cast<void *>(table->claims_.address()),
                             slots,
                             /*probeLimit=*/0};
    ARROW_ASSIGN_OR_RAISE(table->descriptor_,
                          DeviceMemory::copyOf(&described, sizeof(described), memory));

    // The launch reads the range where it reads everything else, so on a
    // card it goes over with the rest.
    ARROW_ASSIGN_OR_RAISE(table->low_, DeviceMemory::copyOf(&low, sizeof(low), memory));

    table->unitPointers_.push_back(reinterpret_cast<void *>(table->descriptor_.address()));
    table->unitPointers_.push_back(reinterpret_cast<void *>(table->low_.address()));
    return table;
  }

  ArrayRef<void *> unitPointers() const override { return unitPointers_; }

  std::optional<SlotClaims> claimsOnCard() const override {
    return SlotClaims{reinterpret_cast<const void *>(claims_.address()), slots_};
  }

  arrow::Result<int64_t> compact() override {
    std::vector<MeldSlotClaim> claims(slots_);
    ARROW_RETURN_NOT_OK(claims_.readInto(
        claims.data(), static_cast<int64_t>(claims.size() * sizeof(MeldSlotClaim))));

    // The answer is assembled from this process's copies, and a table over
    // those shares nothing with anybody, so it says which slots hold a
    // group the host's way: one bit per slot.
    ARROW_ASSIGN_OR_RAISE(SmallVector<MeldColumn> columns, answerColumns(answer_));
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> bits, arrow::AllocateEmptyBitmap(slots_));
    setGroupClaimsAfterLaunch(bits->mutable_data(), claims.data(), slots_);

    MeldGroupTable host{columns.data(),
                        static_cast<int32_t>(columns.size()),
                        groups_.keyColumns,
                        bits->mutable_data(),
                        slots_,
                        /*probeLimit=*/0};
    return compactGroupTable(host);
  }

private:
  RangeTableOnDevice() = default;

  DeviceMemory claims_;
  DeviceMemory columns_;
  DeviceMemory descriptor_;
  DeviceMemory low_;
  int64_t slots_ = 0;
  GroupShape groups_;

  /// The columns the answer is assembled from, which are where the groups
  /// are squeezed down to once the card's claims are back here.
  std::vector<std::shared_ptr<arrow::ArrayData>> answer_;

  SmallVector<void *, 2> unitPointers_;
};

/// The same as the host's: the range says how many slots there are, so
/// there is nothing to guess and nothing to grow into.
class RangeSizingOnDevice : public GroupTableSizing {
public:
  explicit RangeSizingOnDevice(int64_t slots) : slots_(slots) {}

  int64_t slots() const override { return slots_; }
  int64_t probeLimit() const override { return 0; }
  bool grow() override { return false; }

private:
  int64_t slots_;
};

class RangeAllocatorOnDevice : public GroupTableAllocator {
public:
  StringRef name() const override { return rangeGroupTableKind; }

  arrow::Result<std::unique_ptr<GroupTableSizing>>
  sizingFor(const GroupTableDemand &demand) const override {
    ARROW_ASSIGN_OR_RAISE(KeyRange range, keyRangeOf(demand.keyFields));
    return std::make_unique<RangeSizingOnDevice>(range.slots);
  }

  arrow::Result<std::unique_ptr<GroupTableStorage>>
  allocate(ArrayRef<MeldColumn> columns, ArrayRef<std::shared_ptr<arrow::ArrayData>> answer,
           GroupShape groups, GroupKeyFields keyFields, int64_t slots,
           DeviceAllocator *deviceMemory) const override {
    ARROW_ASSIGN_OR_RAISE(KeyRange range, keyRangeOf(keyFields));
    ARROW_ASSIGN_OR_RAISE(
        std::unique_ptr<RangeTableOnDevice> table,
        RangeTableOnDevice::over(columns, answer, groups, range.low, slots, *deviceMemory));
    return std::unique_ptr<GroupTableStorage>(std::move(table));
  }
};

} // namespace

void mlir::meld::registerRangeGroupTableOnDevice() {
  static RangeAllocatorOnDevice allocator;
  registerGroupTableAllocator(Target::Gpu, &allocator);
}
