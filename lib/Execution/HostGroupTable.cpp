//===- HostGroupTable.cpp - A group table over Arrow buffers ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "HostGroupTable.h"

#include "meld/Execution/ArrowTable.h"

#include <optional>

using namespace mlir;
using namespace mlir::meld;

arrow::Result<std::unique_ptr<HostGroupTable>>
HostGroupTable::over(llvm::ArrayRef<std::shared_ptr<arrow::ArrayData>> columns, GroupShape groups,
                     int64_t slots) {
  SmallVector<MeldColumn> described;
  described.reserve(columns.size());
  for (const std::shared_ptr<arrow::ArrayData> &column : columns) {
    // All the runtime does with a column is move a value from one slot to
    // another, so all it is told is how wide one is. The Arrow types are
    // here and nowhere in the generated code, so this is where the width
    // is worked out.
    std::optional<int32_t> bytes = valueBytesOf(*column->type);
    if (!bytes)
      return arrow::Status::NotImplemented("no grouping of a column of type ",
                                           column->type->ToString());
    described.push_back(
        MeldColumn{column->buffers[1]->mutable_data(),
                   column->buffers[0] ? column->buffers[0]->mutable_data() : nullptr, *bytes});
  }

  // One bit per slot, because nothing here shares a table with anybody:
  // the launch that filled one in is over by the time this is read.
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> claims, arrow::AllocateEmptyBitmap(slots));
  return std::unique_ptr<HostGroupTable>(
      new HostGroupTable(std::move(described), std::move(claims), groups, slots));
}

HostGroupTable::HostGroupTable(SmallVector<MeldColumn> columns,
                               std::shared_ptr<arrow::Buffer> claims, GroupShape groups,
                               int64_t slots)
    : columns_(std::move(columns)), claims_(std::move(claims)),
      table_{columns_.data(),
             static_cast<int32_t>(columns_.size()),
             groups.keyColumns,
             claims_->mutable_data(),
             slots,
             groups.probeSlots(slots)},
      unitPointers_{&table_} {}
