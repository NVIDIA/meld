/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// A run of Velox plan nodes, written as a `meld.plan`.
//
// What is written is the text and nothing else: Velox has no Meld linked
// into it, so the plan goes over as what Meld reads, and Meld says whether
// it can run it. A plan is written in terms of what it computes and never of
// what Velox called things, so two drivers of one pipeline write the same
// text and Meld compiles it once.

#pragma once

#include "velox/core/PlanNode.h"

#include <optional>
#include <string>
#include <vector>

namespace facebook::presto::meld {

struct MeldPlan {
  /// The `meld.plan`, reading one table whose columns are `inputType`'s.
  std::string text;

  /// What the first node reads: the rows the operator standing for the
  /// nodes is handed.
  velox::RowTypePtr inputType;

  /// What the last node answers with: the rows the operator hands on.
  velox::RowTypePtr outputType;
};

/// Writes `nodes`, which run in that order over rows of `inputType`, as a
/// plan. They are filters and projections followed by a partial
/// aggregation. `functionPrefix` is what Velox's function names begin with,
/// as in `presto.default.`.
///
/// Returns nothing, and says why in `reason`, where a node or an expression
/// in one is not something the plan can say.
std::optional<MeldPlan> writeMeldPlan(const velox::RowTypePtr &inputType,
                                      const std::vector<velox::core::PlanNodePtr> &nodes,
                                      const std::string &functionPrefix, std::string &reason);

} // namespace facebook::presto::meld
