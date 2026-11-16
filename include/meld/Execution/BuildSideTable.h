//===- BuildSideTable.h - A join's build side, as a table -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The Arrow end of `Runtime/JoinTable.h`: one pass over the rows of the
// side a join pairs against, sorting them into buckets by their keys.
//
// Once per run of a plan, on the card where its keys are on the card and
// on the host otherwise. The build side goes to every call of a unit
// whole, so one table serves all of them.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_BUILDSIDETABLE_H
#define MELD_EXECUTION_BUILDSIDETABLE_H

#include "meld/Execution/FragmentCache.h"
#include "meld/Runtime/JoinTable.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace mlir::meld {

/// One join's build side: the descriptor a unit is handed, and the arrays
/// it points into.
class BuildSideTable {
public:
  BuildSideTable() = default;

  // The descriptor points into the arrays below, which a move keeps.
  BuildSideTable(BuildSideTable &&) noexcept = default;
  BuildSideTable &operator=(BuildSideTable &&) noexcept = default;
  BuildSideTable(const BuildSideTable &) = delete;
  BuildSideTable &operator=(const BuildSideTable &) = delete;

  /// Sorts every row of `fragments` into buckets by the columns
  /// `keyColumns` names, in the order a probe hands its keys over, those
  /// of `nullSafeKeys` pairing a NULL with a NULL; see `MeldJoinTable`.
  /// `fragments` has to be every fragment of the build input, in the order
  /// the unit is handed them, and `schema` is what they are read as.
  ///
  /// Built on the card `card` allocates for, whose context is current,
  /// where it is given and every key column is there; the table is then
  /// left there. Otherwise built here, key columns on a GPU copied here
  /// for it.
  static arrow::Result<BuildSideTable>
  buildOver(ArrayRef<const Fragment *> fragments, const arrow::Schema &schema,
            ArrayRef<unsigned> keyColumns, uint64_t nullSafeKeys, DeviceAllocator *card = nullptr);

  /// Takes what a mark join answers by from `whole`, the build side this
  /// table holds one part of, in place of what the part holds.
  void partOf(const WholeBuildSide &whole);

  /// What a unit is handed.
  const MeldJoinTable &descriptor() const { return table; }

  /// Whether the descriptor points into a card's memory rather than this
  /// machine's.
  bool onDevice() const { return deviceOffsets.present(); }

  /// The most rows any one bucket holds.
  int64_t mostInABucket() const { return most; }

  /// The rows a bucket that holds anything holds on average, rounded up.
  /// One where there is nothing to probe, a bucket found empty still
  /// being a bucket a probing row met.
  int64_t rowsInAFilledBucket() const { return filled > 0 ? (total + filled - 1) / filled : 1; }

private:
  /// The arrays the descriptor points into, here or on the card.
  std::vector<int64_t> offsets;
  std::vector<int64_t> ids;
  DataBuffer deviceOffsets;
  DataBuffer deviceIds;

  MeldJoinTable table{};
  int64_t most = 0;
  int64_t total = 0;
  int64_t filled = 0;
};

} // namespace mlir::meld

#endif // MELD_EXECUTION_BUILDSIDETABLE_H
