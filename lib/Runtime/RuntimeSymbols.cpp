//===- RuntimeSymbols.cpp - What generated code may call --------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/RuntimeSymbols.h"

#include "meld/Runtime/Dates.h"
#include "meld/Runtime/Decimals.h"
#include "meld/Runtime/GroupTable.h"
#include "meld/Runtime/JoinTable.h"
#include "meld/Runtime/Strings.h"

#include <cstring>
#include <vector>

using namespace mlir::meld;

namespace {

/// Never torn down, because what is registered may outlive a static of
/// this library.
std::vector<RuntimeSymbol> &registry() {
  static auto *symbols = new std::vector<RuntimeSymbol>{
      {"meld_group_claim", reinterpret_cast<void *>(&meld_group_claim)},
      {"meld_group_slot", reinterpret_cast<void *>(&meld_group_slot)},
      {"meld_join_rows", reinterpret_cast<void *>(&meld_join_rows)},
      {"meld_join_met_null", reinterpret_cast<void *>(&meld_join_met_null)},
      {"meld_compare_strings", reinterpret_cast<void *>(&meld_compare_strings)},
      {"meld_like", reinterpret_cast<void *>(&meld_like)},
      {"meld_contains", reinterpret_cast<void *>(&meld_contains)},
      {"meld_substring", reinterpret_cast<void *>(&meld_substring)},
      {"meld_year_of_date", reinterpret_cast<void *>(&meld_year_of_date)},
      {"meld_int128_to_double", reinterpret_cast<void *>(&meld_int128_to_double)},
      {"meld_int128_to_float", reinterpret_cast<void *>(&meld_int128_to_float)},
      {"meld_int128_product_fits", reinterpret_cast<void *>(&meld_int128_product_fits)},
      {"meld_int128_sum_fits", reinterpret_cast<void *>(&meld_int128_sum_fits)},
      {"meld_report_overflow", reinterpret_cast<void *>(&meld_report_overflow)},
  };
  return *symbols;
}

} // namespace

std::span<const RuntimeSymbol> mlir::meld::runtimeSymbols() { return registry(); }
