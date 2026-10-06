//===- LaunchAnswer.h - What one run of a unit came to ----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_LAUNCHANSWER_H
#define MELD_EXECUTION_LAUNCHANSWER_H

#include "meld/Runtime/Status.h"

#include <arrow/type_fwd.h>

#include <memory>
#include <variant>

namespace mlir::meld {

/// One run of a unit over one launch: the rows it came to, or the code a
/// unit that could not finish reported instead of them.
using LaunchAnswer = std::variant<std::shared_ptr<arrow::RecordBatch>, MeldStatus>;

} // namespace mlir::meld

#endif // MELD_EXECUTION_LAUNCHANSWER_H
