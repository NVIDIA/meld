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

#include "meld/Execution/GroupTable.h"
#include "meld/Execution/Target.h"
#include "meld/Runtime/GroupTable.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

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

/// Where a table of one kind is put. A kind has one of these per target
/// it runs on, and a target with none cannot run a plan asking for it.
class GroupTableAllocator {
public:
  virtual ~GroupTableAllocator() = default;

  /// The kind it allocates, which is the name the emitter knows it by.
  virtual StringRef name() const = 0;

  /// A table of `slots` slots over `columns` — the output columns as the
  /// launch writes them — which arrives cleared and ready to fill in.
  /// `answer` is those same columns as the answer is assembled from them,
  /// which on a card are this process's copies rather than the card's.
  virtual arrow::Result<std::unique_ptr<GroupTableStorage>>
  allocate(ArrayRef<MeldColumn> columns, ArrayRef<std::shared_ptr<arrow::ArrayData>> answer,
           GroupShape groups, int64_t slots) const = 0;
};

/// Makes `allocator` where `target` puts the tables of the kind it names,
/// in place of any registered for the two, and for as long as the process
/// runs. Each target registers its own as it is opened.
void registerGroupTableAllocator(Target target, const GroupTableAllocator *allocator);

/// Where `target` puts a table of kind `name`, or null where it has none
/// of that kind.
const GroupTableAllocator *groupTableAllocatorFor(Target target, StringRef name);

/// The columns of `answer` as a table reads them: where each one's values
/// and validity bits are, and how wide one value is.
///
/// A width is all a table is told about a column's type, because all it
/// does with a value is move it from one slot to another. The Arrow types
/// are here and nowhere in the generated code, so this is where it is
/// worked out — for a card too, which takes these and puts its own
/// pointers in.
arrow::Result<SmallVector<MeldColumn>>
answerColumns(ArrayRef<std::shared_ptr<arrow::ArrayData>> answer);

} // namespace mlir::meld

#endif // MELD_EXECUTION_GROUPTABLESTORAGE_H
