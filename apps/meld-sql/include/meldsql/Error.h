//===- Error.h - How meld-sql reports a failure ----------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Meld reports a failure as an MLIR diagnostic, because what fails there is
// an operation and a diagnostic can point at it. Most of what fails here is
// not an operation — a file that cannot be read, a query DuckDB rejects, a
// Substrait message with no counterpart in the dialect — so the application
// carries its failures in `llvm::Error` and prints them once, at the top.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_SQL_ERROR_H
#define MELD_SQL_ERROR_H

#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"

namespace meldsql {

/// An error saying `message`.
inline llvm::Error fail(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
}

} // namespace meldsql

#endif // MELD_SQL_ERROR_H
