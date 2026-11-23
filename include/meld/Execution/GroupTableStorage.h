//===- GroupTableStorage.h - What a grouped launch fills in -----*- C++ -*-===//
//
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

#include "meld/Execution/DeviceMemory.h"
#include "meld/Execution/GroupTable.h"
#include "meld/Execution/Target.h"
#include "meld/Runtime/GroupTable.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>

#include <memory>
#include <optional>

namespace mlir::meld {

/// The columns a unit groups by, as the tables they were read from
/// describe them: the name, the type, and whatever metadata came with
/// them. One per key, in the order the keys come in, and null where a key
/// computes rather than reading a column.
///
/// This is how a table learns what is true of the values it will be
/// grouping — that they run between two bounds, that they are dense —
/// none of which Meld knows the meaning of. A key that computes has no
/// column for such a claim to be about, which is why an entry may be
/// null, and a table those claims are the point of should turn such a
/// unit down.
using GroupKeyFields = ArrayRef<std::shared_ptr<arrow::Field>>;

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

  /// Where a table on a card keeps its claims, a `MeldSlotClaim` per slot,
  /// for the groups to be packed without leaving the card; and how many
  /// slots there are. Nothing for a table that keeps them otherwise.
  struct SlotClaims {
    const void *claims = nullptr;
    int64_t slots = 0;
  };
  virtual std::optional<SlotClaims> claimsOnCard() const { return std::nullopt; }

protected:
  GroupTableStorage() = default;
};

/// What one launch's table has to cope with, which is the whole of what
/// the loop running that launch knows.
struct GroupTableDemand {
  /// The rows of the table the launch reads first. A join multiplies the
  /// rows but not the groups, which are the distinct keys of whatever the
  /// rows are made of, so a guess at the groups is a guess from these.
  int64_t rows = 0;

  /// The most groups the launch can meet, which is its pairs: a group is
  /// a distinct key, and there are no more of those than rows for them to
  /// appear in. Negative where a pairing makes more rows than a count of
  /// them holds, a bound that is not a number bounding nothing.
  int64_t mostGroups = 0;

  /// The slots the run asked for, or nothing to be guessed at.
  int64_t asked = 0;

  /// The columns being grouped by, for a table whose size is a fact
  /// about them rather than a guess from the rows.
  GroupKeyFields keyFields;

  /// What `RunOptions::expectedGroups` estimated, or nothing.
  int64_t expectedGroups = 0;
};

/// How big a table of one kind is made, and how much bigger after one
/// turns out too small. One per launch, growing being remembered.
class GroupTableSizing {
public:
  virtual ~GroupTableSizing() = default;

  /// The slots to run the launch over.
  virtual int64_t slots() const = 0;

  /// How far a probe may walk among them, or nothing for a table that is
  /// not probed.
  virtual int64_t probeLimit() const = 0;

  /// Grows to the next table to try, answering whether there was one.
  /// Having none ends the query, so a kind that cannot run out of room
  /// answers no and is never asked twice.
  virtual bool grow() = 0;
};

/// Where a table of one kind is put. A kind has one of these per target
/// it runs on, and a target with none cannot run a plan asking for it.
class GroupTableAllocator {
public:
  virtual ~GroupTableAllocator() = default;

  /// The kind it allocates, which is the name the emitter knows it by.
  virtual StringRef name() const = 0;

  /// How big to make the tables of one launch, which is asked before any
  /// of them is allocated, or an error if can't meet the demand.
  virtual arrow::Result<std::unique_ptr<GroupTableSizing>>
  sizingFor(const GroupTableDemand &demand) const = 0;

  /// A table of `slots` slots over `columns` — the output columns as the
  /// launch writes them — which arrives cleared and ready to fill in.
  /// `answer` is those same columns as the answer is assembled from them,
  /// which on a card are this process's copies rather than the card's.
  /// `keyFields` is the columns being grouped by. A table on a card takes
  /// its memory from `deviceMemory`, the run's allocator, which is null on
  /// the host.
  virtual arrow::Result<std::unique_ptr<GroupTableStorage>>
  allocate(ArrayRef<MeldColumn> columns, ArrayRef<std::shared_ptr<arrow::ArrayData>> answer,
           GroupShape groups, GroupKeyFields keyFields, int64_t slots,
           DeviceAllocator *deviceMemory) const = 0;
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

/// How a table holds a column of `field` while it is filled in: a string
/// key as a `MeldStringKey` per slot, anything else as itself.
std::shared_ptr<arrow::Field> slotFieldOf(const std::shared_ptr<arrow::Field> &field);

/// Whether `type` is the one string keys are held as.
bool holdsStringKeys(const arrow::DataType &type);

/// The first `rows` string keys of `keys`, gathered into a column of
/// `type`, which is UTF-8.
arrow::Result<std::shared_ptr<arrow::ArrayData>>
gatherStringKeys(const arrow::ArrayData &keys, int64_t rows,
                 const std::shared_ptr<arrow::DataType> &type);

} // namespace mlir::meld

#endif // MELD_EXECUTION_GROUPTABLESTORAGE_H
