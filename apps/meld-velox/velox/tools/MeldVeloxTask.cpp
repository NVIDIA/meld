/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs one query as a Velox task twice, once as Velox plans it and once with
// Meld's adapter registered, and says whether the answers agree.
//
// The query is TPC-H Q6's filter and revenue, grouped by supplier, over
// rows made up here, some of whose quantities are NULL. It runs as a
// partial aggregation followed by a final one in a single pipeline, which
// is the shape a Presto worker gives it with the exchange taken out: the
// partial half is what Meld is handed, and Velox's final aggregation folds
// what Meld answered. The rows arrive in more batches than Meld runs over
// at once, so the final aggregation folds several answers per group.
//
// No coordinator, no connector and no Java: the operators are Velox's own,
// the library is loaded as presto_server loads it, and the rows cross the
// Arrow C data interface both ways.

#include "MeldDriverAdapter.h"

#include "velox/common/memory/Memory.h"
#include "velox/core/Expressions.h"
#include "velox/core/PlanNode.h"
#include "velox/core/QueryCtx.h"
#include "velox/exec/Driver.h"
#include "velox/exec/Task.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/vector/FlatVector.h"

#include <folly/init/Init.h>
#include <gflags/gflags.h>

#include <cmath>
#include <iostream>
#include <map>

DEFINE_string(library, "", "The libmeld-velox to load");
DEFINE_int64(rows, 200'000, "How many rows to make up");
DEFINE_int32(batch_rows, 10'000, "How many rows Values hands on at a time");
DEFINE_int64(rows_per_run, 30'000, "How many rows Meld runs over at a time");

using namespace facebook::velox;
namespace meld = facebook::presto::meld;

namespace {

constexpr const char *kPrefix = "presto.default.";

int32_t days(const char *date) { return DATE()->toDays(date); }

core::FieldAccessTypedExprPtr field(const TypePtr &type, const char *name) {
  return std::make_shared<core::FieldAccessTypedExpr>(type, name);
}

core::TypedExprPtr constant(const TypePtr &type, Variant value) {
  return std::make_shared<core::ConstantTypedExpr>(type, std::move(value));
}

core::CallTypedExprPtr call(const TypePtr &type, const std::string &name,
                            std::vector<core::TypedExprPtr> inputs) {
  return std::make_shared<core::CallTypedExpr>(type, std::move(inputs), kPrefix + name);
}

RowTypePtr lineitemType() {
  return ROW({"l_suppkey", "l_quantity", "l_extendedprice", "l_discount", "l_shipdate"},
             {BIGINT(), DOUBLE(), DOUBLE(), DOUBLE(), DATE()});
}

std::vector<RowVectorPtr> makeRows(memory::MemoryPool *pool) {
  std::vector<RowVectorPtr> batches;
  const int32_t first = days("1993-06-01");
  for (int64_t start = 0; start < FLAGS_rows; start += FLAGS_batch_rows) {
    auto size = static_cast<vector_size_t>(std::min<int64_t>(FLAGS_batch_rows, FLAGS_rows - start));
    auto suppkey = BaseVector::create<FlatVector<int64_t>>(BIGINT(), size, pool);
    auto quantity = BaseVector::create<FlatVector<double>>(DOUBLE(), size, pool);
    auto price = BaseVector::create<FlatVector<double>>(DOUBLE(), size, pool);
    auto discount = BaseVector::create<FlatVector<double>>(DOUBLE(), size, pool);
    auto shipdate = BaseVector::create<FlatVector<int32_t>>(DATE(), size, pool);
    for (vector_size_t i = 0; i < size; ++i) {
      int64_t row = start + i;
      suppkey->set(i, row % 7);
      if (row % 97 == 0) {
        quantity->setNull(i, true);
      } else {
        quantity->set(i, static_cast<double>(row % 50 + 1));
      }
      price->set(i, 1000.0 + static_cast<double>(row % 1000) * 1.5);
      discount->set(i, static_cast<double>(row % 11) / 100.0);
      shipdate->set(i, first + static_cast<int32_t>(row % 900));
    }
    batches.push_back(std::make_shared<RowVector>(
        pool, lineitemType(), nullptr, size,
        std::vector<VectorPtr>{suppkey, quantity, price, discount, shipdate}));
  }
  return batches;
}

core::PlanNodePtr makePlan(std::vector<RowVectorPtr> rows) {
  auto values = std::make_shared<core::ValuesNode>("values", std::move(rows));

  auto condition = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          call(BOOLEAN(), "gte",
               {field(DATE(), "l_shipdate"), constant(DATE(), Variant(days("1994-01-01")))}),
          call(BOOLEAN(), "lt",
               {field(DATE(), "l_shipdate"), constant(DATE(), Variant(days("1995-01-01")))}),
          call(BOOLEAN(), "between",
               {field(DOUBLE(), "l_discount"), constant(DOUBLE(), Variant(0.05)),
                constant(DOUBLE(), Variant(0.07))}),
          call(BOOLEAN(), "lt",
               {field(DOUBLE(), "l_quantity"), constant(DOUBLE(), Variant(24.0))})},
      "and");
  auto filter = std::make_shared<core::FilterNode>("filter", condition, values);

  auto project = std::make_shared<core::ProjectNode>(
      "project", std::vector<std::string>{"l_suppkey", "revenue"},
      std::vector<core::TypedExprPtr>{
          field(BIGINT(), "l_suppkey"),
          call(DOUBLE(), "multiply",
               {field(DOUBLE(), "l_extendedprice"), field(DOUBLE(), "l_discount")})},
      filter);

  auto aggregate = [](const TypePtr &type, const char *name, std::vector<core::TypedExprPtr> inputs,
                      std::vector<TypePtr> rawInputTypes) {
    core::AggregationNode::Aggregate result;
    result.call = call(type, name, std::move(inputs));
    result.rawInputTypes = std::move(rawInputTypes);
    return result;
  };

  std::vector<std::string> names{"total", "lines", "least"};
  auto partial = std::make_shared<core::AggregationNode>(
      "partial", core::AggregationNode::Step::kPartial,
      std::vector<core::FieldAccessTypedExprPtr>{field(BIGINT(), "l_suppkey")},
      std::vector<core::FieldAccessTypedExprPtr>{}, names,
      std::vector<core::AggregationNode::Aggregate>{
          aggregate(DOUBLE(), "sum", {field(DOUBLE(), "revenue")}, {DOUBLE()}),
          aggregate(BIGINT(), "count", {}, {}),
          aggregate(DOUBLE(), "min", {field(DOUBLE(), "revenue")}, {DOUBLE()})},
      /*ignoreNullKeys=*/false,
      /*noGroupsSpanBatches=*/false, project);

  return std::make_shared<core::AggregationNode>(
      "final", core::AggregationNode::Step::kFinal,
      std::vector<core::FieldAccessTypedExprPtr>{field(BIGINT(), "l_suppkey")},
      std::vector<core::FieldAccessTypedExprPtr>{}, names,
      std::vector<core::AggregationNode::Aggregate>{
          aggregate(DOUBLE(), "sum", {field(DOUBLE(), "total")}, {DOUBLE()}),
          aggregate(BIGINT(), "count", {field(BIGINT(), "lines")}, {}),
          aggregate(DOUBLE(), "min", {field(DOUBLE(), "least")}, {DOUBLE()})},
      /*ignoreNullKeys=*/false,
      /*noGroupsSpanBatches=*/false, partial);
}

struct Group {
  double total;
  int64_t lines;
  double least;
};

struct Answer {
  std::map<int64_t, Group> groups;
  bool ranOnMeld{false};
};

Answer run(const core::PlanNodePtr &plan, const std::string &taskId) {
  auto task = exec::Task::create(taskId, core::PlanFragment{plan},
                                 /*destination=*/0, core::QueryCtx::create(),
                                 exec::Task::ExecutionMode::kSerial);

  Answer answer;
  while (auto batch = task->next()) {
    auto suppkey = batch->childAt(0)->asFlatVector<int64_t>();
    auto total = batch->childAt(1)->asFlatVector<double>();
    auto lines = batch->childAt(2)->asFlatVector<int64_t>();
    auto least = batch->childAt(3)->asFlatVector<double>();
    for (vector_size_t i = 0; i < batch->size(); ++i) {
      answer.groups[suppkey->valueAt(i)] = {total->valueAt(i), lines->valueAt(i),
                                            least->valueAt(i)};
    }
  }

  for (const auto &pipeline : task->taskStats().pipelineStats) {
    for (const auto &op : pipeline.operatorStats) {
      answer.ranOnMeld |= op.operatorType == "Meld";
    }
  }
  return answer;
}

void print(const char *label, const Answer &answer) {
  std::cout << label << (answer.ranOnMeld ? " (Meld)" : " (Velox)") << ":\n";
  for (const auto &[suppkey, group] : answer.groups) {
    std::cout << "  " << suppkey << ": total=" << group.total << " lines=" << group.lines
              << " least=" << group.least << "\n";
  }
}

bool agree(const Answer &velox, const Answer &meld) {
  if (velox.groups.size() != meld.groups.size()) {
    return false;
  }
  for (const auto &[suppkey, expected] : velox.groups) {
    auto found = meld.groups.find(suppkey);
    if (found == meld.groups.end()) {
      return false;
    }
    const Group &actual = found->second;
    // Sums are added up in another order, and may differ in the last bits.
    double scale = std::max(1.0, std::fabs(expected.total));
    if (std::fabs(actual.total - expected.total) > 1e-9 * scale || actual.lines != expected.lines ||
        actual.least != expected.least) {
      return false;
    }
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  folly::Init init(&argc, &argv);
  if (FLAGS_library.empty()) {
    std::cerr << "meld_velox_task: --library is required\n";
    return 2;
  }

  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  functions::prestosql::registerAllScalarFunctions(kPrefix);
  aggregate::prestosql::registerAllAggregateFunctions(kPrefix);

  auto pool = memory::memoryManager()->addLeafPool();
  auto plan = makePlan(makeRows(pool.get()));

  Answer velox = run(plan, "velox");
  print("velox", velox);

  meld::MeldConfig config;
  config.enabled = true;
  config.libraryPath = FLAGS_library;
  config.rowsPerRun = FLAGS_rows_per_run;
  meld::registerMeld(config, kPrefix);

  Answer meld = run(plan, "meld");
  print("meld", meld);

  if (velox.ranOnMeld || !meld.ranOnMeld) {
    std::cerr << "meld_velox_task: the adapter did not hand the aggregation to Meld\n";
    return 1;
  }
  if (!agree(velox, meld)) {
    std::cerr << "meld_velox_task: Meld and Velox disagree\n";
    return 1;
  }
  std::cout << "Meld and Velox agree\n";
  return 0;
}
