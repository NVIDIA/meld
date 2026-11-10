//===- Strings.cpp - Comparing strings, as the runtime does it -----------===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/Strings.h"

MELD_RT int32_t meld_compare_strings(const uint8_t *lhs, int32_t lhsLength, const uint8_t *rhs,
                                     int32_t rhsLength) {
  int32_t shorter = lhsLength < rhsLength ? lhsLength : rhsLength;
  for (int32_t at = 0; at < shorter; ++at)
    if (lhs[at] != rhs[at])
      return lhs[at] < rhs[at] ? -1 : 1;
  return lhsLength < rhsLength ? -1 : lhsLength > rhsLength ? 1 : 0;
}
