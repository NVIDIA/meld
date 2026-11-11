//===- Dates.cpp - Taking dates apart, as the runtime does it ------------===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/Dates.h"

// As `civilFromDays` in MeldAttrs.cpp finds it. March is taken as the start
// of the year, which puts the leap day last, and the calendar repeats every
// 400 years, which are 146097 days; 719468 moves the count from the cycle
// starting at 0000-03-01 to the epoch.
MELD_RT int64_t meld_year_of_date(int32_t days) {
  int64_t shifted = static_cast<int64_t>(days) + 719468;
  int64_t era = (shifted >= 0 ? shifted : shifted - 146096) / 146097;
  auto dayOfEra = static_cast<uint32_t>(shifted - era * 146097);
  uint32_t yearOfEra = (dayOfEra - dayOfEra / 1460 + dayOfEra / 36524 - dayOfEra / 146096) / 365;
  uint32_t dayOfYear = dayOfEra - (365 * yearOfEra + yearOfEra / 4 - yearOfEra / 100);
  // From March, the months from January on are the ones of the next year.
  uint32_t monthOfYear = (5 * dayOfYear + 2) / 153;
  return static_cast<int64_t>(yearOfEra) + era * 400 + (monthOfYear >= 10);
}
