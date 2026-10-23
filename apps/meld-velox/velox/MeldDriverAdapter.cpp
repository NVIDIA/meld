/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "MeldDriverAdapter.h"

#include "MeldLibrary.h"
#include "MeldOperator.h"
#include "MeldPlanWriter.h"

#include "velox/exec/Driver.h"
#include "velox/vector/arrow/Bridge.h"

#include <folly/Conv.h>
#include <glog/logging.h>

#include <mutex>

namespace facebook::presto::meld {

using namespace facebook::velox;

namespace {

/// What Meld said of a plan: whether it runs, and why not if it does not.
/// Every driver of a pipeline writes the same plan, and only the first has
/// to ask.
struct Verdict {
  bool runs;
  std::string reason;
};

class Adapter {
public:
  Adapter(std::shared_ptr<const MeldLibrary> library, MeldConfig config, std::string functionPrefix)
      : library_(std::move(library)), config_(std::move(config)),
        functionPrefix_(std::move(functionPrefix)) {}

  bool adapt(const exec::DriverFactory &factory, exec::Driver &driver) {
    std::unordered_map<core::PlanNodeId, core::PlanNodePtr> nodes;
    for (const auto &node : factory.planNodes) {
      nodes[node->id()] = node;
    }
    auto nodeOf = [&](const exec::Operator *op) -> core::PlanNodePtr {
      auto found = nodes.find(op->planNodeId());
      return found == nodes.end() ? nullptr : found->second;
    };
    auto isFilterOrProject = [](const core::PlanNodePtr &node) {
      return std::dynamic_pointer_cast<const core::FilterNode>(node) ||
             std::dynamic_pointer_cast<const core::ProjectNode>(node);
    };

    auto operators = driver.operators();
    for (int32_t last = 1; last < static_cast<int32_t>(operators.size()); ++last) {
      auto aggregation =
          std::dynamic_pointer_cast<const core::AggregationNode>(nodeOf(operators[last]));
      if (!aggregation || aggregation->step() != core::AggregationNode::Step::kPartial) {
        continue;
      }

      int32_t first = last;
      while (first > 1 && isFilterOrProject(nodeOf(operators[first - 1]))) {
        --first;
      }

      // The nodes the operators stand for, from the aggregation down to
      // what feeds the first of them. One operator may stand for more than
      // one node, as a FilterProject does for a filter and a projection.
      const auto &sourceId = operators[first - 1]->planNodeId();
      std::vector<core::PlanNodePtr> chain;
      core::PlanNodePtr node = aggregation;
      while (node && node->id() != sourceId) {
        if (node != aggregation && !isFilterOrProject(node)) {
          node = nullptr;
          break;
        }
        chain.insert(chain.begin(), node);
        node = node->sources().size() == 1 ? node->sources()[0] : nullptr;
      }
      if (!node) {
        continue;
      }

      std::string reason;
      auto plan = writeMeldPlan(node->outputType(), chain, functionPrefix_, reason);
      if (!plan) {
        VLOG(1) << "Meld does not run aggregation " << aggregation->id() << ": " << reason;
        continue;
      }

      auto verdict = verdictOn(*plan);
      if (!verdict.runs) {
        VLOG(1) << "Meld does not run aggregation " << aggregation->id() << ": " << verdict.reason;
        continue;
      }

      auto shared = std::make_shared<const MeldPlan>(std::move(*plan));
      std::vector<std::unique_ptr<exec::Operator>> replacement;
      replacement.push_back(std::make_unique<MeldOperator>(
          driver.driverCtx(), operators[first]->operatorId(), aggregation->id(), shared, library_,
          options(), config_.rowsPerRun));
      factory.replaceOperators(driver, first, last + 1, std::move(replacement));
      VLOG(1) << "Meld runs aggregation " << aggregation->id();
      return true;
    }
    return false;
  }

private:
  MeldVeloxOptions options() const { return MeldVeloxOptions{config_.threads, config_.target}; }

  Verdict verdictOn(const MeldPlan &plan) {
    {
      std::lock_guard<std::mutex> held(mutex_);
      auto found = verdicts_.find(plan.text);
      if (found != verdicts_.end()) {
        return found->second;
      }
    }

    Verdict verdict = ask(plan);
    std::lock_guard<std::mutex> held(mutex_);
    return verdicts_.emplace(plan.text, std::move(verdict)).first->second;
  }

  /// Whether Meld runs `plan`, and answers it at the types Velox expects.
  Verdict ask(const MeldPlan &plan) const {
    ArrowSchema answerSchema;
    std::string reason;
    if (!library_->check(plan.text, options(), answerSchema, reason)) {
      return {false, reason};
    }

    auto answered = importFromArrow(answerSchema);
    answerSchema.release(&answerSchema);
    const auto &wanted = plan.outputType;
    if (answered->size() != wanted->size()) {
      return {false,
              fmt::format("Meld answers {} columns, not {}", answered->size(), wanted->size())};
    }
    for (size_t i = 0; i < wanted->size(); ++i) {
      if (!answered->childAt(i)->equivalent(*wanted->childAt(i))) {
        return {false,
                fmt::format("Meld answers column {} as {}, not {}", i,
                            answered->childAt(i)->toString(), wanted->childAt(i)->toString())};
      }
    }
    return {true, {}};
  }

  const std::shared_ptr<const MeldLibrary> library_;
  const MeldConfig config_;
  const std::string functionPrefix_;

  std::mutex mutex_;
  std::unordered_map<std::string, Verdict> verdicts_;
};

} // namespace

MeldConfig MeldConfig::from(const std::unordered_map<std::string, std::string> &values) {
  MeldConfig config;
  auto value = [&](const char *key) -> const std::string * {
    auto found = values.find(key);
    return found == values.end() ? nullptr : &found->second;
  };
  if (auto *enabled = value(kEnabled)) {
    config.enabled = folly::to<bool>(*enabled);
  }
  if (auto *path = value(kLibraryPath)) {
    config.libraryPath = *path;
  }
  if (auto *rows = value(kRowsPerRun)) {
    config.rowsPerRun = folly::to<int64_t>(*rows);
    VELOX_USER_CHECK_GT(config.rowsPerRun, 0, "{} must be positive", kRowsPerRun);
  }
  if (auto *threads = value(kThreads)) {
    config.threads = folly::to<uint32_t>(*threads);
  }
  if (auto *target = value(kTarget)) {
    if (*target == "cpu") {
      config.target = MELD_VELOX_TARGET_CPU;
    } else if (*target == "gpu") {
      config.target = MELD_VELOX_TARGET_GPU;
    } else if (*target == "cudf") {
      config.target = MELD_VELOX_TARGET_CUDF;
    } else {
      VELOX_USER_FAIL("{} is cpu, gpu or cudf, not {}", kTarget, *target);
    }
  }
  return config;
}

void registerMeld(const MeldConfig &config, const std::string &functionPrefix) {
  VELOX_USER_CHECK(!config.libraryPath.empty(), "{} is on, and {} does not say where Meld is",
                   MeldConfig::kEnabled, MeldConfig::kLibraryPath);
  auto adapter =
      std::make_shared<Adapter>(MeldLibrary::load(config.libraryPath), config, functionPrefix);
  exec::DriverFactory::registerAdapter(exec::DriverAdapter{
      "Meld", {}, [adapter](const exec::DriverFactory &factory, exec::Driver &driver) {
        return adapter->adapt(factory, driver);
      }});
}

} // namespace facebook::presto::meld
