//===- ChunkReduction.cpp - Folding what the chunks left behind -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/ChunkReduction.h"

#include "meld/Execution/ArrowTable.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// A group's keys as the merge holds them: the bits of one key column to
/// a word, and after those the words saying which of the keys are NULL.
/// Every key is of a fixed width and none is wider than a word, so
/// nothing is lost, and what the merge does with a key — tell it from
/// another and keep it until it is written back out — needs nothing more
/// than the bits. What the bits cannot say is NULL, which is a group of
/// its own and none of the values a column can hold.
using GroupKey = std::vector<uint64_t>;

/// How one key column is read and written that way. Which it is depends
/// on the column's type and not on the row, so it is settled once for a
/// column rather than asked again at every row.
struct KeyCodec {
  uint64_t (*read)(const arrow::Array &array, int64_t row);
  void (*write)(arrow::ArrayData &data, int64_t row, uint64_t word);
};

template <typename CType> KeyCodec codecFor() {
  return KeyCodec{[](const arrow::Array &array, int64_t row) -> uint64_t {
                    CType value = array.data()->template GetValues<CType>(1)[row];
                    uint64_t word = 0;
                    std::memcpy(&word, &value, sizeof(CType));
                    return word;
                  },
                  [](arrow::ArrayData &data, int64_t row, uint64_t word) {
                    CType value;
                    std::memcpy(&value, &word, sizeof(CType));
                    data.template GetMutableValues<CType>(1)[row] = value;
                  }};
}

std::optional<KeyCodec> keyCodecOf(const arrow::DataType &type) {
  switch (type.id()) {
  case arrow::Type::BOOL:
    // A boolean column is a bitmap rather than an array of elements, so
    // it is the one that cannot be read as the bytes it is made of.
    return KeyCodec{[](const arrow::Array &array, int64_t row) -> uint64_t {
                      return static_cast<const arrow::BooleanArray &>(array).Value(row) ? 1 : 0;
                    },
                    [](arrow::ArrayData &data, int64_t row, uint64_t word) {
                      arrow::bit_util::SetBitTo(data.GetMutableValues<uint8_t>(1, 0), row,
                                                word != 0);
                    }};
  case arrow::Type::INT8:
    return codecFor<int8_t>();
  case arrow::Type::INT16:
    return codecFor<int16_t>();
  case arrow::Type::INT32:
  case arrow::Type::DATE32:
    return codecFor<int32_t>();
  case arrow::Type::INT64:
  case arrow::Type::TIMESTAMP:
    return codecFor<int64_t>();
  case arrow::Type::FLOAT:
    return codecFor<float>();
  case arrow::Type::DOUBLE:
    return codecFor<double>();
  default:
    return std::nullopt;
  }
}

/// The groups the chunks between them found: which one every row of every
/// partial belongs to, and what the groups are.
struct Groups {
  /// One entry per partial, holding a group number per row of it.
  std::vector<std::vector<int64_t>> chunkGroupRows;

  /// The keys of each group, in the order the groups are to be answered
  /// in. Empty when the aggregation groups by nothing, which is one group
  /// with no keys to tell it by.
  std::vector<GroupKey> keys;

  /// How many of them are keys rather than the NULL flags after them.
  unsigned keyColumns = 0;

  int64_t count = 1;

  /// Whether the group's key in `column` is NULL.
  bool isNull(int64_t group, unsigned column) const {
    return (keys[group][keyColumns + column / 64] >> (column % 64)) & 1;
  }
};

/// Gathers the rows the chunks left behind into the groups they belong
/// to. A chunk answered for every group it met, so two chunks that met
/// the same group each left a row for it, and the rows of a group are
/// what is folded together below.
arrow::Result<Groups> reduceChunkGroups(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials,
                                        unsigned keyColumns, const arrow::Schema &schema) {
  Groups groups;

  // Grouping by nothing is one group, and it is a group even when no row
  // fell into it: a count of no rows is zero and a total of none is NULL,
  // which is still an answer and still a row.
  if (keyColumns == 0) {
    for (const std::shared_ptr<arrow::RecordBatch> &partial : partials)
      groups.chunkGroupRows.emplace_back(partial->num_rows(), 0);
    return groups;
  }

  SmallVector<KeyCodec> codecs;
  for (unsigned column = 0; column < keyColumns; ++column) {
    const arrow::Field &field = *schema.field(column);
    std::optional<KeyCodec> codec = keyCodecOf(*field.type());
    if (!codec)
      return arrow::Status::NotImplemented("no combining for a group key of type ",
                                           field.type()->ToString());
    codecs.push_back(*codec);
  }

  // Ordered by the keys themselves, which is not an order anything asked
  // for but is the same one however the input was chunked. Held the other
  // way, by the order the chunks happened to meet the groups in, the
  // answer would come out in a different order for a different number of
  // chunks, and be the same answer only if nobody read the rows in order.
  //
  // TODO(asuhan): replace this implementation with in-place reduction on
  //               the group buffers, it's too slow for high-cardinality.
  unsigned maskWords = (keyColumns + 63) / 64;
  std::map<GroupKey, int64_t> byKey;
  for (const std::shared_ptr<arrow::RecordBatch> &partial : partials) {
    std::vector<int64_t> rows(partial->num_rows());
    for (int64_t row = 0; row < partial->num_rows(); ++row) {
      GroupKey key(keyColumns + maskWords);
      for (unsigned column = 0; column < keyColumns; ++column) {
        // Beside a NULL is whatever the chunk's key column happened to
        // hold, which is not the same thing in every chunk, so the group
        // is told by the flag alone and the payload is put aside.
        if (partial->column(column)->IsNull(row))
          key[keyColumns + column / 64] |= uint64_t{1} << (column % 64);
        else
          key[column] = codecs[column].read(*partial->column(column), row);
      }
      rows[row] = byKey.try_emplace(key, static_cast<int64_t>(byKey.size())).first->second;
    }
    groups.chunkGroupRows.push_back(std::move(rows));
  }

  // The numbers handed out above are in the order the groups turned up,
  // which is not the order they are answered in, so they are renumbered
  // once the last of them is known.
  std::vector<int64_t> answerOf(byKey.size());
  groups.keys.resize(byKey.size());
  int64_t next = 0;
  for (const auto &[key, met] : byKey) {
    answerOf[met] = next;
    groups.keys[next++] = key;
  }
  for (std::vector<int64_t> &rows : groups.chunkGroupRows)
    for (int64_t &group : rows)
      group = answerOf[group];

  groups.keyColumns = keyColumns;
  groups.count = static_cast<int64_t>(byKey.size());
  return groups;
}

/// One of the columns the groups are told apart by, as the answer holds
/// it: the key of every group, in order.
arrow::Result<std::shared_ptr<arrow::Array>> keyColumn(const Groups &groups, unsigned column,
                                                       const arrow::Field &field) {
  // Whatever read the keys can write them, and it has already been asked
  // for once, so this is a type the codec knows.
  KeyCodec codec = *keyCodecOf(*field.type());

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ArrayData> data,
                        allocateColumn(field, groups.count));
  for (int64_t row = 0; row < groups.count; ++row) {
    codec.write(*data, row, groups.keys[row][column]);
    if (field.nullable() && !groups.isNull(row, column))
      arrow::bit_util::SetBit(data->buffers[0]->mutable_data(), row);
  }
  return arrow::MakeArray(data);
}

/// Folds one column of the running totals the chunks left behind into the
/// value each group answers with. Propagates NaN and negative zero.
template <typename CType> CType compareNanPropagating(CType running, CType value, bool isMin) {
  if constexpr (std::is_floating_point_v<CType>) {
    if (std::isnan(running) || std::isnan(value))
      return std::numeric_limits<CType>::quiet_NaN();
    if (running == 0 && value == 0)
      return std::signbit(running) == isMin ? running : value;
  }
  bool below = value < running;
  return below == isMin ? value : running;
}

template <typename ArrowType>
arrow::Result<std::shared_ptr<arrow::Array>>
combineColumn(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials, int column,
              AggregateKind kind, const arrow::Field &field, const Groups &groups) {
  using CType = typename ArrowType::c_type;

  std::vector<CType> running(groups.count, CType{});
  // A byte a group rather than a bit, because the flag is read and written
  // a group at a time in no order, which a bitmap pays for in masking and
  // in a read before every write.
  std::vector<char> seen(groups.count, 0);
  for (auto [partial, rows] : llvm::zip_equal(partials, groups.chunkGroupRows)) {
    const auto &values =
        static_cast<const arrow::NumericArray<ArrowType> &>(*partial->column(column));
    for (int64_t row = 0; row < values.length(); ++row) {
      // A chunk that saw no rows left a NULL behind, and a NULL is not a
      // value: it moves neither the running total nor the flag.
      if (values.IsNull(row))
        continue;

      int64_t group = rows[row];
      CType value = values.Value(row);
      if (!seen[group]) {
        running[group] = value;
        seen[group] = 1;
        continue;
      }
      switch (kind) {
      // Combining is not repeating: a count of counts is their sum.
      case AggregateKind::Count:
      case AggregateKind::Sum:
        running[group] += value;
        break;
      case AggregateKind::Min:
        running[group] = compareNanPropagating(running[group], value, /*isMin=*/true);
        break;
      case AggregateKind::Max:
        running[group] = compareNanPropagating(running[group], value, /*isMin=*/false);
        break;
      }
    }
  }

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ArrayData> data,
                        allocateColumn(field, groups.count));
  for (int64_t row = 0; row < groups.count; ++row) {
    // Nothing seen leaves the zero a count of no rows answers with; a
    // SUM, MIN or MAX of no rows says so with its validity bit instead.
    data->GetMutableValues<CType>(1)[row] = running[row];
    if (field.nullable() && seen[row])
      arrow::bit_util::SetBit(data->buffers[0]->mutable_data(), row);
  }
  return arrow::MakeArray(data);
}

arrow::Result<std::shared_ptr<arrow::Array>>
combineColumnOf(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials, int column,
                AggregateKind kind, const arrow::Field &field, const Groups &groups) {
  switch (field.type()->id()) {
  case arrow::Type::INT8:
    return combineColumn<arrow::Int8Type>(partials, column, kind, field, groups);
  case arrow::Type::INT16:
    return combineColumn<arrow::Int16Type>(partials, column, kind, field, groups);
  case arrow::Type::INT32:
    return combineColumn<arrow::Int32Type>(partials, column, kind, field, groups);
  case arrow::Type::INT64:
    return combineColumn<arrow::Int64Type>(partials, column, kind, field, groups);
  case arrow::Type::FLOAT:
    return combineColumn<arrow::FloatType>(partials, column, kind, field, groups);
  case arrow::Type::DOUBLE:
    return combineColumn<arrow::DoubleType>(partials, column, kind, field, groups);
  case arrow::Type::DATE32:
    return combineColumn<arrow::Date32Type>(partials, column, kind, field, groups);
  case arrow::Type::TIMESTAMP:
    return combineColumn<arrow::TimestampType>(partials, column, kind, field, groups);
  default:
    return arrow::Status::NotImplemented("no combining for ", field.type()->ToString());
  }
}

/// Divides one column of totals by the counts beside them, which is the
/// last step of an average.
///
/// `SumArrowType` is the wider type the totals were added up in and
/// `ArrowType` the narrower one the average answers in. Taking the
/// quotient in the wider and narrowing it is what makes the average of
/// values that overflowed their own type come out in that type anyway,
/// and nothing is lost by the narrowing: an average of values of a type
/// lies between the least and the greatest of them, so it is a value that
/// type can hold.
template <typename SumArrowType, typename ArrowType>
arrow::Result<std::shared_ptr<arrow::Array>> averageColumn(const arrow::Array &sums,
                                                           const arrow::Int64Array &counts,
                                                           const arrow::Field &field) {
  using SumCType = typename SumArrowType::c_type;
  using CType = typename ArrowType::c_type;
  const auto &totals = static_cast<const arrow::NumericArray<SumArrowType> &>(sums);

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ArrayData> data,
                        allocateColumn(field, totals.length()));
  for (int64_t row = 0; row < totals.length(); ++row) {
    // A total of no values is NULL and its count is zero, which are the
    // same row said two ways; either is reason enough not to divide, and
    // what is left behind is the zero the column was allocated with.
    if (totals.IsNull(row) || counts.Value(row) == 0)
      continue;

    // The count divides in the type the total was kept in, so that an
    // average of floating-point values is not truncated to an integer by
    // the count alone.
    data->GetMutableValues<CType>(1)[row] =
        static_cast<CType>(totals.Value(row) / static_cast<SumCType>(counts.Value(row)));
    if (field.nullable())
      arrow::bit_util::SetBit(data->buffers[0]->mutable_data(), row);
  }
  return arrow::MakeArray(data);
}

} // namespace

arrow::Result<std::shared_ptr<arrow::Array>> mlir::meld::averageOf(const arrow::Array &sums,
                                                                   const arrow::Array &counts,
                                                                   const arrow::Field &field) {
  // The counts are a column the unit was asked for rather than one the
  // plan wrote, and it is asked for in exactly one type.
  const auto &counted = static_cast<const arrow::Int64Array &>(counts);

  // `field` is the column the average answers in, which is narrower than
  // the totals beside it were added up in: every integral average adds up
  // in an i64 and every floating-point one in an fp64. The two types have
  // to be paired here exactly as `averageSumType` paired them, because
  // the totals are read as the one and written as the other.
  switch (field.type()->id()) {
  case arrow::Type::INT8:
    return averageColumn<arrow::Int64Type, arrow::Int8Type>(sums, counted, field);
  case arrow::Type::INT16:
    return averageColumn<arrow::Int64Type, arrow::Int16Type>(sums, counted, field);
  case arrow::Type::INT32:
    return averageColumn<arrow::Int64Type, arrow::Int32Type>(sums, counted, field);
  case arrow::Type::INT64:
    return averageColumn<arrow::Int64Type, arrow::Int64Type>(sums, counted, field);
  case arrow::Type::FLOAT:
    return averageColumn<arrow::DoubleType, arrow::FloatType>(sums, counted, field);
  case arrow::Type::DOUBLE:
    return averageColumn<arrow::DoubleType, arrow::DoubleType>(sums, counted, field);
  default:
    return arrow::Status::NotImplemented("no average of ", field.type()->ToString());
  }
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>>
mlir::meld::combinePartials(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials,
                            const Aggregation &aggregation,
                            const std::shared_ptr<arrow::Schema> &schema) {
  ARROW_ASSIGN_OR_RAISE(Groups groups, reduceChunkGroups(partials, aggregation.keys, *schema));

  arrow::ArrayVector columns;
  columns.reserve(aggregation.keys + aggregation.measures.size());
  for (unsigned key = 0; key < aggregation.keys; ++key) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> built,
                          keyColumn(groups, key, *schema->field(key)));
    columns.push_back(std::move(built));
  }
  for (auto [measure, kind] : llvm::enumerate(aggregation.measures)) {
    int column = static_cast<int>(aggregation.keys + measure);
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> combined,
                          combineColumnOf(partials, column, kind, *schema->field(column), groups));
    columns.push_back(std::move(combined));
  }
  return arrow::RecordBatch::Make(schema, groups.count, std::move(columns));
}
