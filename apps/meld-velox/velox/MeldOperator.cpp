/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "MeldOperator.h"

#include "velox/vector/arrow/Bridge.h"

namespace facebook::presto::meld {

using namespace facebook::velox;

namespace {

/// Meld reads plain columns: a dictionary or a constant is laid out flat on
/// the way over rather than understood on the other side.
ArrowOptions arrowOptions() {
  ArrowOptions options;
  options.flattenDictionary = true;
  options.flattenConstant = true;
  return options;
}

} // namespace

MeldOperator::MeldOperator(exec::DriverCtx *driverCtx, int32_t operatorId,
                           const core::PlanNodeId &planNodeId, std::shared_ptr<const MeldPlan> plan,
                           std::shared_ptr<const MeldLibrary> library, MeldVeloxOptions options,
                           int64_t rowsPerRun)
    : Operator(driverCtx, plan->outputType, operatorId, planNodeId, "Meld"), plan_(std::move(plan)),
      library_(std::move(library)), options_(options), rowsPerRun_(rowsPerRun) {}

void MeldOperator::addInput(RowVectorPtr input) {
  if (input->size() == 0) {
    return;
  }
  // A column the scan has not read yet is read now: what goes over is
  // values, and not the promise of them.
  input->loadedVector();

  gathered_.emplace_back();
  exportToArrow(input, gathered_.back(), pool(), arrowOptions());
  gatheredRows_ += input->size();

  if (gatheredRows_ >= rowsPerRun_) {
    run();
  }
}

void MeldOperator::noMoreInput() {
  Operator::noMoreInput();
  if (gatheredRows_ > 0) {
    run();
  }
}

RowVectorPtr MeldOperator::getOutput() { return std::move(output_); }

void MeldOperator::run() {
  VELOX_CHECK_NULL(output_);

  ArrowSchema schema;
  exportToArrow(BaseVector::create(plan_->inputType, 0, pool()), schema, arrowOptions());

  ArrowSchema answerSchema;
  ArrowArray answer;
  std::vector<ArrowArray> batches = std::move(gathered_);
  gathered_.clear();
  gatheredRows_ = 0;
  library_->run(plan_->text, options_, schema, batches.data(), batches.size(), answerSchema,
                answer);

  auto answered = importFromArrowAsOwner(answerSchema, answer, pool());
  auto *row = answered->as<RowVector>();
  VELOX_CHECK_NOT_NULL(row, "Meld answered with something other than rows");

  // Meld names its answer's columns after their places; Velox's names are
  // the plan's.
  const auto &outputType = plan_->outputType;
  VELOX_CHECK_EQ(row->childrenSize(), outputType->size());
  for (size_t i = 0; i < outputType->size(); ++i) {
    VELOX_CHECK(row->childAt(i)->type()->equivalent(*outputType->childAt(i)),
                "Meld answered column {} as {}, not {}", i, row->childAt(i)->type()->toString(),
                outputType->childAt(i)->toString());
  }
  output_ = std::make_shared<RowVector>(pool(), outputType, nullptr, row->size(), row->children());
}

void MeldOperator::releaseGathered() {
  for (auto &batch : gathered_) {
    if (batch.release) {
      batch.release(&batch);
    }
  }
  gathered_.clear();
  gatheredRows_ = 0;
}

void MeldOperator::close() {
  releaseGathered();
  output_.reset();
  Operator::close();
}

} // namespace facebook::presto::meld
