//===- RuntimeSymbols.cpp - What generated code may call --------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/RuntimeSymbols.h"

#include "meld/Runtime/GroupTable.h"

using namespace mlir::meld;

namespace {

const RuntimeSymbol symbols[] = {
    {"meld_group_slot", reinterpret_cast<void *>(&meld_group_slot)},
    {"meld_group_compact", reinterpret_cast<void *>(&meld_group_compact)},
};

} // namespace

std::span<const RuntimeSymbol> mlir::meld::runtimeSymbols() { return symbols; }
