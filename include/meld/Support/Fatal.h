//===- Fatal.h - Ending a process that cannot go on -------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_SUPPORT_FATAL_H
#define MELD_SUPPORT_FATAL_H

#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"

namespace mlir::meld {

/// Reports `reason` and ends the process with a non-zero status. Prints the
/// reason alone: a stack trace invites a bug report to LLVM, which is not
/// whose bug this is.
[[noreturn]] inline void fatal(const llvm::Twine &reason) {
  llvm::report_fatal_error(reason, /*GenCrashDiag=*/false);
}

} // namespace mlir::meld

#endif // MELD_SUPPORT_FATAL_H
