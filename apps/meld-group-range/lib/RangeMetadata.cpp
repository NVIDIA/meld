//===- RangeMetadata.cpp - The range a column says it holds -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "RangeMetadata.h"

#include "meldgrouprange/RangeGroupTable.h"

#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "llvm/ADT/StringExtras.h"

#include <arrow/api.h>

using namespace mlir;
using namespace mlir::meld;

arrow::Result<KeyRange> mlir::meld::keyRangeOf(GroupKeyFields keyFields) {
  // A unit grouping by two keys or by a string was turned down while it
  // was lowered. What is left for here is a key that is no column of a
  // table: an expression over one, which nothing said a range about.
  if (keyFields.size() != 1 || !keyFields.front())
    return arrow::Status::Invalid("a group table of kind '", rangeGroupTableKind,
                                  "' is over the range of a column, and this unit groups by "
                                  "something worked out rather than read");

  const arrow::Field &key = *keyFields.front();
  const std::shared_ptr<const arrow::KeyValueMetadata> &metadata = key.metadata();

  auto read = [&](const char *name, int64_t &into) -> arrow::Status {
    int found = metadata ? metadata->FindKey(name) : -1;
    if (found < 0)
      return arrow::Status::Invalid("the column '", key.name(), "' says no '", name,
                                    "', so there is no range to keep its groups in");
    if (!llvm::to_integer(metadata->value(found), into))
      return arrow::Status::Invalid("the column '", key.name(), "' says its '", name, "' is '",
                                    metadata->value(found), "', which is no whole number");
    return arrow::Status::OK();
  };

  KeyRange range;
  ARROW_RETURN_NOT_OK(read(rangeLowMetadata, range.low));
  ARROW_RETURN_NOT_OK(read(rangeSlotsMetadata, range.slots));

  if (range.slots <= 0)
    return arrow::Status::Invalid("the column '", key.name(), "' says it holds ", range.slots,
                                  " keys, which is no range to group by");
  return range;
}

GroupTableChooser
mlir::meld::rangeGroupTableChooser(const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables) {
  return [&tables](AggregateOp aggregateOp) -> StringRef {
    SmallVector<GroupKeyColumn> keys = groupKeyColumnsOf(aggregateOp);
    if (keys.size() != 1 || !keys.front())
      return openAddressingGroupTableKind;

    auto table = tables.find(llvm::join(keys.front().table.getAsValueRange<StringAttr>(), "."));
    if (table == tables.end())
      return openAddressingGroupTableKind;

    std::shared_ptr<arrow::Field> field =
        table->second->schema()->GetFieldByName(keys.front().column.str());
    if (!field || !keyRangeOf({field}).ok())
      return openAddressingGroupTableKind;
    return rangeGroupTableKind;
  };
}
