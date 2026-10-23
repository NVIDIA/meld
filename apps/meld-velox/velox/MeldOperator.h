/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The operator a run of filters, projections and a partial aggregation is
// replaced with: it hands the rows to Meld and hands on what Meld answers.
//
// Meld runs over a whole table and not over a stream, so the rows are
// gathered into a table first. A partial aggregation's answer is only ever
// folded into a final one, which does not mind how many answers there were
// for a group, so a table is a share of the input and not all of it: once
// enough rows have been gathered they are run, and gathering starts again.

#pragma once

#include "MeldLibrary.h"
#include "MeldPlanWriter.h"

#include "velox/exec/Operator.h"

#include <vector>

namespace facebook::presto::meld {

class MeldOperator : public velox::exec::Operator {
public:
  MeldOperator(velox::exec::DriverCtx *driverCtx, int32_t operatorId,
               const velox::core::PlanNodeId &planNodeId, std::shared_ptr<const MeldPlan> plan,
               std::shared_ptr<const MeldLibrary> library, MeldVeloxOptions options,
               int64_t rowsPerRun);

  bool needsInput() const override { return !noMoreInput_ && !output_; }

  void addInput(velox::RowVectorPtr input) override;

  void noMoreInput() override;

  velox::RowVectorPtr getOutput() override;

  velox::exec::BlockingReason isBlocked(velox::ContinueFuture * /*future*/) override {
    return velox::exec::BlockingReason::kNotBlocked;
  }

  bool isFinished() override { return noMoreInput_ && !output_; }

  void close() override;

private:
  /// Runs Meld over what has been gathered, leaving its answer in
  /// `output_`.
  void run();

  void releaseGathered();

  const std::shared_ptr<const MeldPlan> plan_;
  const std::shared_ptr<const MeldLibrary> library_;
  const MeldVeloxOptions options_;
  const int64_t rowsPerRun_;

  std::vector<ArrowArray> gathered_;
  int64_t gatheredRows_{0};
  velox::RowVectorPtr output_;
};

} // namespace facebook::presto::meld
