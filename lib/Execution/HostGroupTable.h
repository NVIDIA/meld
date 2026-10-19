//===- HostGroupTable.h - A group table over Arrow buffers ------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_HOSTGROUPTABLE_H
#define MELD_EXECUTION_HOSTGROUPTABLE_H

#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Runtime/GroupTable.h"

#include "llvm/ADT/ArrayRef.h"

#include <arrow/api.h>

#include <vector>

namespace mlir::meld {

/// A group table over Arrow buffers on the host: the columns as the
/// runtime reads them, which slots hold a group, and the descriptor a unit
/// is handed.
///
/// Both targets reach one. A CPU launch fills this in and compacts it.
/// A launch on a card fills in a table of the card's and this goes over
/// the copies that come back, which is where the one compaction runs.
class HostGroupTable {
public:
  /// A table of `slots` slots over `columns`, whose buffers it points at
  /// and does not own. The claims arrive cleared, which reads as empty.
  static arrow::Result<HostGroupTable>
  over(llvm::ArrayRef<std::shared_ptr<arrow::ArrayData>> columns, GroupShape groups, int64_t slots);

  HostGroupTable(HostGroupTable &&) noexcept = default;
  HostGroupTable &operator=(HostGroupTable &&) noexcept = default;

  /// What follows the columns in a unit's outputs, handed over unread.
  void *descriptor() { return &table_; }

  /// Which slots hold a group, one bit each, for a launch on a card to
  /// say so into once its own claims are back.
  uint8_t *claims() { return claims_->mutable_data(); }

  /// Squeezes the groups down to the front of the columns, answering how
  /// many there were.
  int64_t compact() const { return compactGroupTable(table_); }

private:
  HostGroupTable(std::vector<MeldColumn> columns, std::shared_ptr<arrow::Buffer> claims,
                 GroupShape groups, int64_t slots);

  /// A vector rather than a `SmallVector` because `table_` points into
  /// it, and only a vector keeps its buffer where it was when it moves.
  std::vector<MeldColumn> columns_;
  std::shared_ptr<arrow::Buffer> claims_;
  MeldGroupTable table_;
};

} // namespace mlir::meld

#endif // MELD_EXECUTION_HOSTGROUPTABLE_H
