//===- HostGroupTable.cpp - A group table over Arrow buffers ----*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "HashGroupTable.h"

#include "meld/Execution/FragmentCache.h"

#include <algorithm>
#include <bit>

using namespace mlir;
using namespace mlir::meld;

//===----------------------------------------------------------------------===//
// How big
//===----------------------------------------------------------------------===//

namespace {

/// The most slots any table is given, which is the largest power of two
/// an int64 holds. Nothing is allocated anywhere near it; it is what a
/// table that cannot be outgrown comes to when nothing bounds it.
constexpr int64_t mostSlotsThereAre = int64_t{1} << 62;

/// `slots` rounded up to a power of two, and never nothing or more than
/// `mostSlotsThereAre`. A power of two, because the slot a hash lands in
/// is its low bits.
int64_t rounded(int64_t slots) {
  return static_cast<int64_t>(
      std::bit_ceil(static_cast<uint64_t>(std::clamp<int64_t>(slots, 1, mostSlotsThereAre))));
}

/// The most slots a table over `groups` groups is ever given: twice them,
/// rounded up, so that it is at most half full however the keys fall.
///
/// The groups are clamped first because they are a pairing's count as
/// well as a scan's, and twice a number near the top of an int64 is not
/// a number.
int64_t mostSlotsFor(int64_t groups) {
  return rounded(std::clamp<int64_t>(groups, 1, mostSlotsThereAre / 2) * 2);
}

/// The slots a table over `rows` rows starts with: a tenth of them, with
/// a floor under it, or room for the groups expected among them where
/// that is more.
int64_t slotsToStartWith(int64_t rows, int64_t expectedGroups) {
  // Below this a table is not worth shrinking.
  constexpr int64_t smallestTable = 4096;

  int64_t guessed = rounded(std::max(rows / 10, smallestTable));
  if (expectedGroups > 0)
    guessed = std::max(guessed, mostSlotsFor(std::min(expectedGroups, rows)));
  return std::min(guessed, mostSlotsFor(rows));
}

} // namespace

HashTableSizing::HashTableSizing(const GroupTableDemand &demand)
    : mostSlots_(demand.mostGroups < 0 ? mostSlotsThereAre : mostSlotsFor(demand.mostGroups)),
      everyRow_(mostSlotsFor(demand.rows)),
      slots_(std::min(demand.asked > 0 ? rounded(demand.asked)
                                       : slotsToStartWith(demand.rows, demand.expectedGroups),
                      mostSlots_)) {}

/// Far enough that linear probing only walks a table out when it is
/// nearly full.
int64_t HashTableSizing::probeLimit() const {
  constexpr int64_t farEnough = 256;

  // Nowhere to grow to, so the walk runs to the end where a slot is free.
  if (slots_ >= mostSlots_)
    return slots_;
  return std::min(slots_, farEnough);
}

bool HashTableSizing::grow() {
  // A launch that filled its table ran over every row for nothing, which
  // costs as much as the run that fits, so a guess that was low is not
  // tried again a little higher: the next table has room for every row
  // the launch reads, and doubles past that only where a join pairs them.
  //
  // Doubled only where doubling stays under the ceiling, which also keeps
  // it a number: `mostSlots_` is at most half of what an int64 has room
  // for, so twice anything below it is still one.
  int64_t wider = slots_ >= mostSlots_ / 2 ? mostSlots_ : std::min(rounded(slots_ * 2), mostSlots_);
  if (slots_ < everyRow_)
    wider = std::max(wider, std::min(everyRow_, mostSlots_));
  if (wider <= slots_)
    return false;
  slots_ = wider;
  return true;
}

//===----------------------------------------------------------------------===//
// Where
//===----------------------------------------------------------------------===//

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
  StringRef name() const override { return openAddressingGroupTableKind; }

  arrow::Result<std::unique_ptr<GroupTableSizing>>
  sizingFor(const GroupTableDemand &demand) const override {
    return std::make_unique<HashTableSizing>(demand);
  }

  arrow::Result<std::unique_ptr<GroupTableStorage>>
  allocate(ArrayRef<MeldColumn> columns, ArrayRef<std::shared_ptr<arrow::ArrayData>>,
           GroupShape groups, GroupKeyFields, int64_t slots, DeviceAllocator *) const override {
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
