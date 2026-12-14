//===- GroupTableKind.h - Where a group's running totals are ----*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The emitter's face of a group table: all a unit asks of one is the slot
// a row's keys belong in, and everything about how that slot is found is
// behind this.
//
// Meld's own table is a hash table in the output buffers themselves, but
// nothing above here says so. A table that addresses a dense key range
// directly, or one that partitions rather than probes, is this interface
// and an implementation of `Execution/GroupTableStorage.h` — the side that
// allocates what a launch fills in and reads the groups back out.
//
// Public, and dependent on nothing of the lowering but `GroupTableSite`,
// so that a table can be written and registered from outside Meld.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CONVERSION_GROUPTABLEKIND_H
#define MELD_CONVERSION_GROUPTABLEKIND_H

#include "meld/Conversion/EmitSite.h"
#include "meld/Execution/GroupTable.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"

#include <memory>

namespace mlir::meld {

/// Where a row's group is: the slot it sits at, and whether the table had
/// one for it. A table with no room left for a new group answers no, and
/// the row folds into nothing.
struct GroupSlot {
  Value index;
  Value found;
};

/// What a group table is given to write its code with: the unit's output
/// buffers, how they are to be read, and the few things it takes to reach
/// them.
class GroupTableSite : public EmitSite {
public:
  /// The output buffers as the unit was handed them: two pointers per
  /// column, and then the pointers that follow the columns.
  virtual Value outputBuffers() = 0;

  /// The `which`th of those pointers.
  virtual Value bufferPointerAt(int64_t which) = 0;

  /// The types of the columns, the keys first and the measures after
  /// them.
  virtual ArrayRef<Type> fieldTypes() = 0;

  /// How many of those columns are keys, which is what a slot is found
  /// by. How many slots there are and how far a probe may walk are not
  /// here: they are chosen per launch, and a unit reads them out of
  /// whatever the storage hands it.
  virtual int32_t keyColumns() = 0;

  /// How many words the keys are packed into: one each, and two for a
  /// string.
  virtual int64_t keyWords() = 0;

  /// The word the unit reports through, which is how a table says it is
  /// full.
  virtual Value status() = 0;

  /// What a measure of a group no row has reached yet holds, one per
  /// measure, in the order the measure columns come in.
  virtual ArrayRef<Value> measureIdentities() = 0;

  /// Room for `words` 64-bit words in the unit's own frame, which is
  /// where everything handed to the runtime a row at a time goes. One
  /// array serves every row, so this belongs above the loops.
  virtual Value wordBuffer(int64_t words) = 0;

  /// Writes `values` into `buffer`, a word each and a string's view as its
  /// pointer and length, and answers the mask of which of them are NULL.
  virtual Value packWords(Value buffer, ArrayRef<FieldValue> values) = 0;

  /// Whether every lane of a launch reaches into the one table, as on a
  /// card, rather than a thread having its own. A shared table's claims
  /// are a `MeldSlotClaim` a slot, and one a thread has to itself a bit.
  virtual bool shared() = 0;

  /// Writes `value` into column `column` at `slot`, its validity bit
  /// included, the way the unit's machine writes a bit other lanes may be
  /// writing beside it.
  virtual void storeField(int64_t column, Value slot, FieldValue value) = 0;

  /// A declaration of one of the runtime's functions, added to the module
  /// the first time it is asked for.
  virtual LLVM::LLVMFuncOp runtimeFunction(StringRef name, Type result,
                                           ArrayRef<Type> arguments) = 0;
};

/// Finding a row's slot, for one unit being built: whatever the table
/// laid out above that unit's loops, and the code every row runs.
class GroupTableSlots {
public:
  virtual ~GroupTableSlots() = default;

  /// The slot the group of `keys` keeps its running totals in. The keys
  /// arrive as the table is to see them, two standing for one value
  /// already being the same bits.
  virtual GroupSlot emitSlotOf(ArrayRef<FieldValue> keys) = 0;
};

/// One way of keeping a group's running totals. Stateless, and shared by
/// every unit built over a table of this kind.
class GroupTableKind {
public:
  virtual ~GroupTableKind() = default;

  /// The name a plan asks for this table by, which is also the name of
  /// the storage that goes with it.
  virtual StringRef name() const = 0;

  /// Lays out what every row's search needs, once per unit, before any
  /// row is read, and answers what the rows then ask.
  ///
  /// Or nothing, where the unit is not one this table can serve: a table
  /// that addresses a key range directly has no answer for a plan grouping
  /// by a string. Say why through `emitError(site.loc())` before answering
  /// so, because nothing above here knows what was wrong with it.
  virtual std::unique_ptr<GroupTableSlots> open(GroupTableSite &site) const = 0;
};

/// Makes `kind` the table its name names, in place of any registered
/// under that name, and for as long as the process runs.
///
/// For startup: nothing holds this against a plan being lowered at the
/// same time.
void registerGroupTableKind(const GroupTableKind *kind);

/// The table `name` asks for, or null where none answers to it.
const GroupTableKind *groupTableKindFor(StringRef name);

} // namespace mlir::meld

#endif // MELD_CONVERSION_GROUPTABLEKIND_H
