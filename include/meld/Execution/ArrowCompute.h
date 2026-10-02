//===- ArrowCompute.h - Reaching Arrow's kernels ----------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What every caller of Arrow's compute kernels has to do before calling
// one. Meld compiles the work a row pays for and asks Arrow for the work
// a whole column pays for once — the sort behind ORDER BY, the division
// behind AVG — so there is more than one such caller and this is what
// they share.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_ARROWCOMPUTE_H
#define MELD_EXECUTION_ARROWCOMPUTE_H

#include <arrow/compute/initialize.h>
#include <arrow/status.h>

namespace mlir::meld {

/// Puts Arrow's kernels in its function registry, once.
///
/// The kernels are a library beside Arrow's own and register themselves
/// when asked rather than when loaded, so a call by name — which is how
/// Arrow's compute functions are reached — finds nothing until this has
/// run. Every entry point that calls a kernel calls this first: which of
/// them runs first is not something any of them can know, and the one
/// that does pays for it.
inline arrow::Status initializeCompute() {
  static arrow::Status initialized = arrow::compute::Initialize();
  return initialized;
}

} // namespace mlir::meld

#endif // MELD_EXECUTION_ARROWCOMPUTE_H
