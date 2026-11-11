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

#include <cstring>
#include <limits>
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
  for (const auto &column : answer) {
    auto bytes = valueBytesOf(*column->type);
    if (!bytes)
      return arrow::Status::NotImplemented("no grouping of a column of type ",
                                           column->type->ToString());
    columns.push_back(MeldColumn{column->buffers[1]->mutable_data(),
                                 column->buffers[0] ? column->buffers[0]->mutable_data() : nullptr,
                                 *bytes, holdsStringKeys(*column->type)});
  }
  return columns;
}

namespace {

const std::shared_ptr<arrow::DataType> &stringKeysType() {
  static const auto type = arrow::fixed_size_binary(sizeof(MeldStringKey));
  return type;
}

} // namespace

std::shared_ptr<arrow::Field> mlir::meld::slotFieldOf(const std::shared_ptr<arrow::Field> &field) {
  if (field->type()->id() != arrow::Type::STRING)
    return field;
  return field->WithType(stringKeysType());
}

bool mlir::meld::holdsStringKeys(const arrow::DataType &type) {
  return type.Equals(*stringKeysType());
}

arrow::Result<std::shared_ptr<arrow::ArrayData>>
mlir::meld::gatherStringKeys(const arrow::ArrayData &keys, int64_t rows,
                             const std::shared_ptr<arrow::DataType> &type) {
  const auto *views = keys.GetValues<MeldStringKey>(1);
  const uint8_t *validity = keys.buffers[0] ? keys.buffers[0]->data() : nullptr;
  auto valid = [&](int64_t row) {
    return validity == nullptr || arrow::bit_util::GetBit(validity, row);
  };

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> offsets,
                        arrow::AllocateBuffer((rows + 1) * static_cast<int64_t>(sizeof(int32_t))));
  auto *offset = offsets->mutable_data_as<int32_t>();
  int64_t total = 0;
  for (int64_t row = 0; row < rows; ++row) {
    offset[row] = static_cast<int32_t>(total);
    if (valid(row))
      total += views[row].length;
    if (total > std::numeric_limits<int32_t>::max())
      return arrow::Status::CapacityError("string keys over 2 GiB");
  }
  offset[rows] = static_cast<int32_t>(total);

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> chars, arrow::AllocateBuffer(total));
  for (int64_t row = 0; row < rows; ++row)
    if (valid(row) && views[row].length > 0)
      std::memcpy(chars->mutable_data() + offset[row], views[row].bytes, views[row].length);

  return arrow::ArrayData::Make(type, rows, {keys.buffers[0], std::move(offsets), std::move(chars)},
                                arrow::kUnknownNullCount);
}
