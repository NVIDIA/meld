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

/// What a column of a bound table has to say for this table to group by
/// it: the key its first slot holds and how many keys it holds, both
/// decimal integers in the column's Arrow metadata.
///
/// A range is a fact about a column, so it travels with the column rather
/// than being told to this table once. Two dense columns of one table have
/// their own ranges, and a query grouping by either is sized from the one
/// it grouped by. A column that says nothing is one this table cannot
/// serve, and a query grouping by it is turned down rather than guessed
/// at.
inline constexpr const char *rangeLowMetadata = "range.low";
inline constexpr const char *rangeSlotsMetadata = "range.slots";

/// Registers the table, for as long as the process runs. A plan naming
/// `rangeGroupTableKind` then groups through it, on either target, over
/// whatever range the column it groups by says it holds.
void registerRangeGroupTable();

} // namespace mlir::meld

#endif // MELD_GROUP_RANGE_RANGEGROUPTABLE_H
