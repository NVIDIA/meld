//===- Target.cpp - Where a plan runs ---------------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/Target.h"

#include "meld/Config.h"

using namespace mlir;
using namespace mlir::meld;

StringRef mlir::meld::targetName(Target target) {
  switch (target) {
  case Target::Cpu:
    return "cpu";
  case Target::Gpu:
    return "gpu";
  case Target::Cudf:
    return "cudf";
  }
  return "unknown";
}

bool mlir::meld::isAvailable(Target target) {
  switch (target) {
  case Target::Cpu:
    return true;
  case Target::Gpu:
    return MELD_ENABLE_CUDA;
  case Target::Cudf:
    return MELD_ENABLE_CUDF;
  }
  return false;
}

StringRef mlir::meld::unavailableBecause(Target target) {
  switch (target) {
  case Target::Cpu:
    return "";
  case Target::Gpu:
    if (!MELD_ENABLE_NVPTX)
      return "this build has no NVPTX target to compile plans with";
    return "this build has no CUDA driver to run compiled plans with";
  case Target::Cudf:
    if (!MELD_ENABLE_CUDA)
      return "this build cannot reach a GPU at all";
    return "this build was configured without cuDF";
  }
  return "";
}
