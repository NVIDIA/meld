//===- Target.h - Where a plan runs -----------------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_TARGET_H
#define MELD_EXECUTION_TARGET_H

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

namespace mlir::meld {

/// Where a plan's execution units run.
enum class Target {
  /// Meld's own code, on this machine's cores. Always available.
  Cpu,

  /// Meld's own code, compiled to PTX and run on an NVIDIA GPU. The same
  /// loop body as the CPU's, differing only in where a thread's first row
  /// and its stride come from.
  Gpu,

  /// cuDF's kernels, on an NVIDIA GPU. Not Meld's code at all: the plan is
  /// turned into cuDF library calls.
  Cudf,
};

/// The name `--target` knows it by.
StringRef targetName(Target target);

/// Whether this build of Meld has the target compiled in. What a build can
/// do depends on the machine it was configured on, so a target may be a
/// perfectly good one that this build simply cannot reach.
bool isAvailable(Target target);

/// Why `target` is not available, for a build that does not have it.
StringRef unavailableBecause(Target target);

} // namespace mlir::meld

#endif // MELD_EXECUTION_TARGET_H
