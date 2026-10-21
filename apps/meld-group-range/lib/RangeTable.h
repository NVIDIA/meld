//===- RangeTable.h - What the two halves agree about -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Private to this application: the storage writes one of these and the
// emitted code hands the pointer back unread, so what is in it is nobody
// else's business. Meld only says that a table may put some pointers after
// the unit's output columns.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_GROUP_RANGE_RANGETABLE_H
#define MELD_GROUP_RANGE_RANGETABLE_H

#include "meld/Runtime/GroupTable.h"
#include "meld/Runtime/Status.h"

#include <cstdint>

/// The table one launch fills in. Meld's own `MeldGroupTable` is in it
/// whole, because the groups are read back out with `compactGroupTable`
/// and that is what it takes — only `probeLimit` means nothing here, this
/// table having nothing to probe.
struct MeldRangeTable {
  MeldGroupTable table;

  /// The key of slot zero.
  int64_t low;
};

extern "C" {

/// The slot holding the group of `key`, claiming it if this is the group's
/// first row, or `meldNoGroupSlot` where the key is outside the range.
///
/// The same bargain `meld_group_slot` makes, and for the same reason: a
/// claimed slot has its key written and its measures started at
/// `measureWords`, one word per measure column, because folding into an
/// identity is what lets a group's first row take no special path.
///
/// The key is read as an unsigned number, so one comparison catches a key
/// below the range and one above it at once — and a negative key, which
/// arrives as a very large one, is simply outside every range.
int64_t meld_range_group_slot(const MeldRangeTable *range, MeldStatus *status, uint64_t key,
                              bool keyIsNull, const uint64_t *measureWords);

} // extern "C"

namespace mlir::meld {

/// The other half of `registerRangeGroupTable`, which is in the other file
/// because the two link against different things.
void registerRangeGroupTableStorage(int64_t low, int64_t slots);

} // namespace mlir::meld

#endif // MELD_GROUP_RANGE_RANGETABLE_H
