//===- GroupTableStorage.cpp - What a grouped launch fills in ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/GroupTableStorage.h"

#include "HashGroupTable.h"

#include "meld/Execution/ArrowTable.h"

#include "llvm/ADT/StringMap.h"

#include <map>
#include <optional>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// What every target has put a table of some kind, by name. Leaked, and
/// never emptied: an allocator is registered for as long as the process
/// runs.
///
/// This machine's cores are here from the start, being the one target no
/// build is without. Every other registers its own as it is opened.
std::map<Target, llvm::StringMap<const GroupTableAllocator *>> &registry() {
  static auto *allocators = [] {
    auto *registered = new std::map<Target, llvm::StringMap<const GroupTableAllocator *>>;
    (*registered)[Target::Cpu].insert({hostGroupTable()->name(), hostGroupTable()});
    return registered;
  }();
  return *allocators;
}

} // namespace

void mlir::meld::registerGroupTableAllocator(Target target, const GroupTableAllocator *allocator) {
  registry()[target][allocator->name()] = allocator;
}

const GroupTableAllocator *mlir::meld::groupTableAllocatorFor(Target target, StringRef name) {
  auto target_ = registry().find(target);
  if (target_ == registry().end())
    return nullptr;
  return target_->second.lookup(name);
}

arrow::Result<SmallVector<MeldColumn>>
mlir::meld::answerColumns(ArrayRef<std::shared_ptr<arrow::ArrayData>> answer) {
  SmallVector<MeldColumn> columns;
  columns.reserve(answer.size());
  for (const std::shared_ptr<arrow::ArrayData> &column : answer) {
    std::optional<int32_t> bytes = valueBytesOf(*column->type);
    if (!bytes)
      return arrow::Status::NotImplemented("no grouping of a column of type ",
                                           column->type->ToString());
    columns.push_back(MeldColumn{column->buffers[1]->mutable_data(),
                                 column->buffers[0] ? column->buffers[0]->mutable_data() : nullptr,
                                 *bytes});
  }
  return columns;
}
