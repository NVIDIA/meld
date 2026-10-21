//===- RangeGroupTable.h - A directly addressed group table -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The whole of what a program using this has to say. Everything else is
// between Meld and the interfaces in `meld/Conversion/GroupTableKind.h`
// and `meld/Execution/GroupTableStorage.h`.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_GROUP_RANGE_RANGEGROUPTABLE_H
#define MELD_GROUP_RANGE_RANGEGROUPTABLE_H

#include <cstdint>

namespace mlir::meld {

/// The name a plan asks for this table by.
inline constexpr const char *rangeGroupTableKind = "range";

/// Registers a table over the keys `[low, low + slots)`, for as long as the
/// process runs. A plan naming `rangeGroupTableKind` then groups through
/// it, on either target.
///
/// The range is the storage's, handed to each launch rather than compiled
/// into it, so a unit built for this table runs over any range. One range
/// for the whole process is this registration's limit, not the table's: a
/// key outside it has nowhere to go, and the query fails rather than
/// guessing wider.
void registerRangeGroupTable(int64_t low, int64_t slots);

} // namespace mlir::meld

#endif // MELD_GROUP_RANGE_RANGEGROUPTABLE_H
