//===- HostGroupTable.h - A group table over Arrow buffers ------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_HOSTGROUPTABLE_H
#define MELD_EXECUTION_HOSTGROUPTABLE_H

#include "meld/Execution/GroupTable.h"
#include "meld/Execution/GroupTableStorage.h"
#include "meld/Runtime/GroupTable.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>

namespace mlir::meld {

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

#endif // MELD_EXECUTION_HOSTGROUPTABLE_H
