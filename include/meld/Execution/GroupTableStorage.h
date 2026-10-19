//===- GroupTableStorage.h - What a grouped launch fills in -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The executor's face of a group table: what one takes beyond the output
// columns, allocated before a launch and read after it.
//
// The other half of `Conversion/GroupTableKind.h`. That one writes the
// code that finds a row's slot; this one puts the table where that code
// will look and turns what the launch left into rows.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_GROUPTABLESTORAGE_H
#define MELD_EXECUTION_GROUPTABLESTORAGE_H

#include "mlir/Support/LLVM.h"

#include <arrow/api.h>

#include <memory>

namespace mlir::meld {

/// A group table for one launch. Held where nothing moves it, because
/// what a unit is handed are pointers into it.
class GroupTableStorage {
public:
  virtual ~GroupTableStorage() = default;

  GroupTableStorage(const GroupTableStorage &) = delete;
  GroupTableStorage &operator=(const GroupTableStorage &) = delete;

  /// The pointers that follow the unit's output columns, which it hands
  /// to the runtime unread. Into the memory the launch runs in, which for
  /// a card is not this process's.
  virtual ArrayRef<void *> unitPointers() const = 0;

  /// Squeezes the groups the launch left down to the front of the columns
  /// the answer is assembled from, and says how many groups there were.
  ///
  /// A table is sparse by construction and an answer's rows have to be
  /// next to each other, which is what this is for. It runs on the host
  /// whichever target filled the table in: a group's new home can be a
  /// slot another group has not been read out of yet, so nothing may be
  /// walking the table while it happens, and a launch's lanes all run the
  /// same code — there is nowhere in a kernel for work that happens once.
  virtual arrow::Result<int64_t> compact() = 0;

protected:
  GroupTableStorage() = default;
};

} // namespace mlir::meld

#endif // MELD_EXECUTION_GROUPTABLESTORAGE_H
