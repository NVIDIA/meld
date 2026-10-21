//===- RangeTable.h - What the halves of this table tell each other *- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Private to this application. There are three files because the three
// faces link against different things: the emitted code needs no Arrow,
// the storage does, and the device storage needs a build that can reach a
// card.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_GROUP_RANGE_RANGETABLE_H
#define MELD_GROUP_RANGE_RANGETABLE_H

#include <cstdint>

namespace mlir::meld {

/// Where this table's description sits among the pointers that follow the
/// unit's output columns. A plain `MeldGroupTable`: what a row does with a
/// slot once it has one is the same here as anywhere, so what describes it
/// is Meld's own.
inline constexpr int64_t rangeDescriptorPointer = 0;

/// Where the key the first slot holds sits among them: one `int64_t`, read
/// by the emitted code above the loops.
///
/// Here rather than in the generated code because a range is a fact about
/// a column, and which column a unit groups by is not something the
/// generated code should have been compiled for. A pointer of its own
/// rather than a field of the descriptor so that the emitted code needs to
/// know no layout but its own.
inline constexpr int64_t rangeLowPointer = 1;

/// Registers where the tables go: `[low, low + slots)` in the host's
/// memory, and the same on every card this build can reach.
void registerRangeGroupTableStorage(int64_t low, int64_t slots);
void registerRangeGroupTableOnDevice(int64_t low, int64_t slots);

} // namespace mlir::meld

#endif // MELD_GROUP_RANGE_RANGETABLE_H
