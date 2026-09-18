//===- MeldToExecutionUnit.h - Plans to callable code -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CONVERSION_MELDTOEXECUTIONUNIT_H
#define MELD_CONVERSION_MELDTOEXECUTIONUNIT_H

#include <memory>

namespace mlir {
class Pass;

namespace meld {

/// Replaces each `meld.root` with the function that computes it: one loop
/// over the rows of the root's scan, with its filters and projections fused
/// into the body. See `meld/Execution/ExecutionUnitABI.h` for how the
/// function is called.
std::unique_ptr<Pass> createConvertMeldToExecutionUnitPass();

} // namespace meld
} // namespace mlir

#endif // MELD_CONVERSION_MELDTOEXECUTIONUNIT_H
