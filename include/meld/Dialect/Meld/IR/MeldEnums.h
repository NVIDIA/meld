//===- MeldEnums.h - Enumerations in the meld dialect -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDENUMS_H
#define MELD_DIALECT_MELD_IR_MELDENUMS_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <optional>

#include "meld/Dialect/Meld/IR/MeldEnums.h.inc"

namespace mlir::meld {

/// Whether `direction` puts the greater of two values first.
inline bool isDescending(SortDirection direction) {
  return direction == SortDirection::DescNullsFirst || direction == SortDirection::DescNullsLast;
}

/// Whether `direction` puts NULL before every value rather than after
/// every value. NULL is neither greater nor smaller than a value, so
/// where it goes is said outright and does not follow from the direction.
inline bool putsNullsFirst(SortDirection direction) {
  return direction == SortDirection::AscNullsFirst || direction == SortDirection::DescNullsFirst;
}

} // namespace mlir::meld

#endif // MELD_DIALECT_MELD_IR_MELDENUMS_H
