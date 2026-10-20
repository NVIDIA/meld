//===- Lowering.cpp - What a plan is lowered with ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld-builtin/Builtin.h"

#include "Builtins.h"

void mlir::meld::registerBuiltinLowering() {
  registerBuiltinAggregateFolds();
  registerBuiltinMeasureLayouts();
  registerBuiltinGroupTableKinds();
}
