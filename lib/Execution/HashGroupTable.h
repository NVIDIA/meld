//===- HashGroupTable.h - Meld's own group table ----------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_HASHGROUPTABLE_H
#define MELD_EXECUTION_HASHGROUPTABLE_H

#include "meld/Execution/GroupTable.h"
#include "meld/Execution/GroupTableStorage.h"
#include "meld/Runtime/GroupTable.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>

namespace mlir::meld {

/// How big a hash table is made, and how much bigger after one turns out
/// too small. Shared by the table on this machine's cores and the one on
/// a card: the slot a hash lands in is its low bits either way, so both
/// want a power of two. A table that turns out too small grows at once to
/// room for every row the launch reads being its own group, and by doubling
/// past that, which a join's pairs can still outgrow.
///
/// Low to start with on purpose: a slot is a row of the answer in every
/// column, so sizing for every row being its own group spends twice the
/// input per launch — on a card, memory the next query's columns would
/// have been in.
class HashTableSizing : public GroupTableSizing {
public:
  explicit HashTableSizing(const GroupTableDemand &demand);

  int64_t slots() const override { return slots_; }
  int64_t probeLimit() const override;
  bool grow() override;

private:
  /// The table this one cannot be grown past, which is of the groups
  /// there can be rather than of the rows.
  int64_t mostSlots_;
  /// Room for every row the launch reads being its own group.
  int64_t everyRow_;
  int64_t slots_;
};

/// A hash table over buffers this process can reach.
///
/// Both targets end at one. A CPU launch fills this in and compacts it.
/// A launch on a card fills in a table of the card's, and this goes over
/// the copies that come back, which is where the one compaction runs.
class HostGroupTable : public GroupTableStorage {
public:
  /// A table of `slots` slots over `columns`, whose buffers it points at
  /// and does not own. The claims arrive cleared, which reads as empty.
  static arrow::Result<std::unique_ptr<HostGroupTable>> over(llvm::ArrayRef<MeldColumn> columns,
                                                             GroupShape groups, int64_t slots);

  llvm::ArrayRef<void *> unitPointers() const override { return unitPointers_; }

  arrow::Result<int64_t> compact() override { return compactGroupTable(table_); }

  /// Which slots hold a group, one bit each, for a launch on a card to
  /// say so into once its own claims are back.
  uint8_t *claims() { return claims_->mutable_data(); }

private:
  HostGroupTable(llvm::ArrayRef<MeldColumn> columns, std::shared_ptr<arrow::Buffer> claims,
                 GroupShape groups, int64_t slots);

  SmallVector<MeldColumn> columns_;
  std::shared_ptr<arrow::Buffer> claims_;
  MeldGroupTable table_;

  /// The descriptor, which is the one pointer a unit is handed beyond its
  /// columns.
  SmallVector<void *, 1> unitPointers_;
};

/// Where this machine's cores put a group table, which is the built-in
/// the registry starts with.
const GroupTableAllocator *hostGroupTable();

} // namespace mlir::meld

#endif // MELD_EXECUTION_HASHGROUPTABLE_H
