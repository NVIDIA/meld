//===- Dates.h - Taking dates apart, as the runtime does it -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What generated code calls to find where a date, held as Substrait holds
// one, a count of days from 1970-01-01, falls in the calendar. Nothing about
// a plan changes how this is done, so it is compiled once here rather than
// into every unit.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_DATES_H
#define MELD_RUNTIME_DATES_H

#include "meld/Runtime/Column.h"

#include <cstdint>

extern "C" {

/// The year of the proleptic Gregorian calendar that the date `days` from
/// 1970-01-01 falls in.
MELD_RT int64_t meld_year_of_date(int32_t days);

} // extern "C"

#endif // MELD_RUNTIME_DATES_H
