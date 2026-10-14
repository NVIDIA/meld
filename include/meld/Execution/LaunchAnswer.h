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

#include <cstdint>
#include <memory>
#include <variant>

namespace mlir::meld {

/// A run of a unit that did not finish: why, and the output rows it turned
/// out to want where that is what stopped it.
///
/// The rows are exact rather than a lower bound, a unit counting every row
/// it could not write, so one more attempt is always the last.
struct LaunchIncomplete {
  MeldStatus status = meldStatusOk;
  int64_t roomNeeded = 0;
};

/// One run of a unit over one launch: the rows it came to, or why it came
/// to none.
using LaunchAnswer = std::variant<std::shared_ptr<arrow::RecordBatch>, LaunchIncomplete>;

} // namespace mlir::meld

#endif // MELD_EXECUTION_LAUNCHANSWER_H
