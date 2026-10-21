//===- RangeMetadata.h - The range a column says it holds -------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_GROUP_RANGE_RANGEMETADATA_H
#define MELD_GROUP_RANGE_RANGEMETADATA_H

#include "meld/Execution/GroupTableStorage.h"

#include <arrow/result.h>

#include <cstdint>

namespace mlir::meld {

struct KeyRange {
  int64_t low = 0;
  int64_t slots = 0;
};

arrow::Result<KeyRange> keyRangeOf(GroupKeyFields keyFields);

} // namespace mlir::meld

#endif // MELD_GROUP_RANGE_RANGEMETADATA_H
