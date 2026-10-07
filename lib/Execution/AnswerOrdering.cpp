//===- AnswerOrdering.cpp - Putting a root's answer in order ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/AnswerOrdering.h"

#include "meld/Execution/ArrowCompute.h"

#include "llvm/ADT/STLExtras.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::meld;

namespace compute = arrow::compute;

namespace {

/// Where `direction` puts NULL, as Arrow says it.
compute::NullPlacement nullPlacementOf(SortDirection direction) {
  return putsNullsFirst(direction) ? compute::NullPlacement::AtStart
                                   : compute::NullPlacement::AtEnd;
}

/// Which way `direction` compares values, as Arrow says it.
compute::SortOrder sortOrderOf(SortDirection direction) {
  return isDescending(direction) ? compute::SortOrder::Descending : compute::SortOrder::Ascending;
}

/// `table` ordered by `keys`.
///
/// Arrow is given one null placement for the whole sort, and SQL and
/// Substrait give every key its own. So the placement Arrow is given is
/// the first key's, and a key wanting the other one is ordered by whether
/// it is NULL before it is ordered by its value: the column added for it
/// is false exactly where the key is NULL, so ordering by that column
/// alone gathers the key's NULLs into a block at the end the key asked
/// for. The placement Arrow was given then decides nothing about that key
/// — inside the block every row is NULL and outside it none is — which is
/// what makes the two orderings the one Arrow can carry out.
///
/// The added columns are ordered by and never answered with: the rows come
/// back from the table as it arrived, under the indices the sort worked
/// out.
arrow::Result<std::shared_ptr<arrow::Table>> orderTable(const std::shared_ptr<arrow::Table> &table,
                                                        ArrayRef<SortKey> keys) {
  ARROW_RETURN_NOT_OK(initializeCompute());

  compute::NullPlacement placement = nullPlacementOf(keys.front().direction);

  std::shared_ptr<arrow::Table> ordered = table;
  std::vector<compute::SortKey> sortKeys;
  sortKeys.reserve(keys.size());
  for (const SortKey &key : keys) {
    auto column = static_cast<int>(key.column);
    const std::shared_ptr<arrow::Field> &field = table->field(column);

    if (field->nullable() && nullPlacementOf(key.direction) != placement) {
      ARROW_ASSIGN_OR_RAISE(arrow::Datum valid,
                            compute::IsValid(arrow::Datum(table->column(column))));
      // Ascending puts false first, which is where the NULLs are.
      compute::SortOrder nullOrder = putsNullsFirst(key.direction) ? compute::SortOrder::Ascending
                                                                   : compute::SortOrder::Descending;
      ARROW_ASSIGN_OR_RAISE(ordered,
                            ordered->AddColumn(ordered->num_columns(),
                                               arrow::field(field->name() + " is not null",
                                                            arrow::boolean(), /*nullable=*/false),
                                               valid.chunked_array()));
      sortKeys.emplace_back(arrow::FieldRef(ordered->num_columns() - 1), nullOrder);
    }

    sortKeys.emplace_back(arrow::FieldRef(column), sortOrderOf(key.direction));
  }

  compute::SortOptions options(std::move(sortKeys), placement);
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> indices,
                        compute::SortIndices(arrow::Datum(ordered), options));
  ARROW_ASSIGN_OR_RAISE(arrow::Datum taken,
                        compute::Take(arrow::Datum(table), arrow::Datum(indices)));
  return taken.table();
}

/// `table` with `offset` rows skipped and the `count` after them kept, or
/// every row left where the count is `allRows`. An offset past the last
/// row leaves nothing, which is a window like any other and not an error:
/// a page beyond the end of the answer is empty.
std::shared_ptr<arrow::Table> windowOf(const std::shared_ptr<arrow::Table> &table, int64_t offset,
                                       int64_t count) {
  int64_t skipped = std::min(offset, table->num_rows());
  int64_t left = table->num_rows() - skipped;
  return table->Slice(skipped, count == FetchOp::allRows ? left : std::min(count, left));
}

} // namespace

FailureOr<Ordering> mlir::meld::orderingOf(ArrayRef<Operation *> stages) {
  Ordering ordering;
  ordering.reserve(stages.size());

  for (Operation *stage : stages) {
    if (auto fetchOp = dyn_cast<FetchOp>(stage)) {
      OrderingStage window;
      window.offset = fetchOp.getOffset();
      window.count = fetchOp.getCount();
      ordering.push_back(std::move(window));
      continue;
    }

    auto sortOp = cast<SortOp>(stage);
    std::optional<SmallVector<unsigned>> keyFields = sortOp.getKeyFields();
    if (!keyFields)
      return sortOp.emitError() << "no ordering by a key that is not a field of the rows "
                                   "ordered: a sort is a pipeline breaker, so the rows a "
                                   "computed key would be worked out from have been "
                                   "written and left behind by the time it runs. The "
                                   "meld.project computing such a key belongs below the "
                                   "sort";

    // Dictionary encoding of string doesn't preserve the order.
    ArrayRef<Type> fieldTypes = sortOp.getInput().getType().getFieldTypes();
    for (unsigned field : *keyFields) {
      Type fieldType = fieldTypes[field];
      if (auto nullableType = dyn_cast<NullableType>(fieldType))
        fieldType = nullableType.getValueType();
      if (isa<DictStringType>(fieldType))
        return sortOp.emitError() << "ordering by dictionary-encoded field " << field
                                  << " not supported yet";
    }

    OrderingStage sorted;
    for (auto [field, direction] :
         llvm::zip_equal(*keyFields, sortOp.getDirections().getAsRange<SortDirectionAttr>()))
      sorted.keys.push_back({field, direction.getValue()});
    ordering.push_back(std::move(sorted));
  }
  return ordering;
}

arrow::Result<std::shared_ptr<arrow::Table>>
mlir::meld::applyOrdering(std::shared_ptr<arrow::Table> table, const Ordering &ordering) {
  for (const OrderingStage &stage : ordering) {
    if (stage.orders()) {
      ARROW_ASSIGN_OR_RAISE(table, orderTable(table, stage.keys));
    }
    if (!stage.takesEveryRow())
      table = windowOf(table, stage.offset, stage.count);
  }
  return table;
}
