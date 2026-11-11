//===- ChunkReduction.cpp - Folding what the calls left behind --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/ChunkReduction.h"

#include "meld/Execution/ArrowCompute.h"
#include "meld/Execution/ArrowTable.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

using namespace mlir;
using namespace mlir::meld;

namespace compute = arrow::compute;

namespace {

/// A group's keys as the merge holds them: the bits of one key column to
/// a word, and after those the words saying which of the keys are NULL.
/// Every key is of a fixed width and none is wider than a word, so
/// nothing is lost, and what the merge does with a key — tell it from
/// another and keep it until it is written back out — needs nothing more
/// than the bits. What the bits cannot say is NULL, which is a group of
/// its own and none of the values a column can hold. A string key is its
/// bytes in `strings`, in the order of the string columns, and leaves its
/// word zero.
struct GroupKey {
  std::vector<uint64_t> words;
  std::vector<std::string> strings;

  bool operator<(const GroupKey &other) const {
    return std::tie(words, strings) < std::tie(other.words, other.strings);
  }
};

bool isStringKey(const arrow::DataType &type) { return type.id() == arrow::Type::STRING; }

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
  case arrow::Type::DECIMAL32:
    return codecFor<int32_t>();
  case arrow::Type::INT64:
  case arrow::Type::TIMESTAMP:
  case arrow::Type::DECIMAL64:
    return codecFor<int64_t>();
  case arrow::Type::FLOAT:
    return codecFor<float>();
  case arrow::Type::DOUBLE:
    return codecFor<double>();
  default:
    return std::nullopt;
  }
}

/// The groups the calls between them found: which one every row of every
/// partial belongs to, and what the groups are.
struct Groups {
  /// One entry per partial, holding a group number per row of it.
  std::vector<std::vector<int64_t>> partialGroupRows;

  /// The keys of each group, in the order the groups are to be answered
  /// in. Empty when the aggregation groups by nothing, which is one group
  /// with no keys to tell it by.
  std::vector<GroupKey> keys;

  /// How many of them are keys rather than the NULL flags after them.
  unsigned keyColumns = 0;

  /// Which key columns are strings.
  SmallVector<bool> stringKeys;

  int64_t count = 1;

  /// Whether the group's key in `column` is NULL.
  bool isNull(int64_t group, unsigned column) const {
    return (keys[group].words[keyColumns + column / 64] >> (column % 64)) & 1;
  }
};

/// Gathers the rows the calls left behind into the groups they belong
/// to. A call answered for every group it met, so two calls that met
/// the same group each left a row for it, and the rows of a group are
/// what is folded together below.
arrow::Result<Groups> reducePartialGroups(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials,
                                          unsigned keyColumns, const arrow::Schema &schema) {
  Groups groups;

  // Grouping by nothing is one group, and it is a group even when no row
  // fell into it: a count of no rows is zero and a total of none is NULL,
  // which is still an answer and still a row.
  if (keyColumns == 0) {
    for (const auto &partial : partials)
      groups.partialGroupRows.emplace_back(partial->num_rows(), 0);
    return groups;
  }

  SmallVector<std::optional<KeyCodec>> codecs;
  for (unsigned column = 0; column < keyColumns; ++column) {
    const arrow::Field &field = *schema.field(column);
    groups.stringKeys.push_back(isStringKey(*field.type()));
    if (groups.stringKeys.back()) {
      codecs.push_back(std::nullopt);
      continue;
    }
    auto codec = keyCodecOf(*field.type());
    if (!codec)
      return arrow::Status::NotImplemented("no combining for a group key of type ",
                                           field.type()->ToString());
    codecs.push_back(*codec);
  }

  // Ordered by the keys themselves, which is not an order anything asked
  // for but is the same one however the input was split. Held the other
  // way, by the order the calls happened to meet the groups in, the
  // answer would come out in a different order for a different number of
  // calls, and be the same answer only if nobody read the rows in order.
  //
  // TODO(asuhan): replace this implementation with in-place reduction on
  //               the group buffers, it's too slow for high-cardinality.
  unsigned maskWords = (keyColumns + 63) / 64;
  std::map<GroupKey, int64_t> byKey;
  for (const auto &partial : partials) {
    std::vector<int64_t> rows(partial->num_rows());
    for (int64_t row = 0; row < partial->num_rows(); ++row) {
      GroupKey key;
      key.words.resize(keyColumns + maskWords);
      for (unsigned column = 0; column < keyColumns; ++column) {
        const arrow::Array &keys = *partial->column(column);
        // Beside a NULL is whatever the partial's key column happened to
        // hold, which is not the same thing in every one of them, so the
        // group is told by the flag alone and the payload is put aside.
        bool isNull = keys.IsNull(row);
        if (isNull)
          key.words[keyColumns + column / 64] |= uint64_t{1} << (column % 64);
        if (!codecs[column])
          key.strings.emplace_back(
              isNull ? std::string_view()
                     : static_cast<const arrow::StringArray &>(keys).GetView(row));
        else if (!isNull)
          key.words[column] = codecs[column]->read(keys, row);
      }
      rows[row] = byKey.try_emplace(key, static_cast<int64_t>(byKey.size())).first->second;
    }
    groups.partialGroupRows.push_back(std::move(rows));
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
  for (auto &rows : groups.partialGroupRows)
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
  if (isStringKey(*field.type())) {
    auto strings =
        static_cast<size_t>(llvm::count(ArrayRef(groups.stringKeys).take_front(column), true));
    arrow::StringBuilder builder;
    ARROW_RETURN_NOT_OK(builder.Reserve(groups.count));
    for (int64_t row = 0; row < groups.count; ++row) {
      if (groups.isNull(row, column))
        ARROW_RETURN_NOT_OK(builder.AppendNull());
      else
        ARROW_RETURN_NOT_OK(builder.Append(groups.keys[row].strings[strings]));
    }
    return builder.Finish();
  }

  // Whatever read the keys can write them, and it has already been asked
  // for once, so this is a type the codec knows.
  KeyCodec codec = *keyCodecOf(*field.type());

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ArrayData> data,
                        allocateColumn(field, groups.count));
  for (int64_t row = 0; row < groups.count; ++row) {
    codec.write(*data, row, groups.keys[row].words[column]);
    if (field.nullable() && !groups.isNull(row, column))
      arrow::bit_util::SetBit(data->buffers[0]->mutable_data(), row);
  }
  return arrow::MakeArray(data);
}

/// Folds one column of the running totals the calls left behind into the
/// value each group answers with.
/// The values are read as the elements they are stored as, which is the
/// one thing a decimal and an integer of its width have in common.
template <typename CType>
arrow::Result<std::shared_ptr<arrow::Array>>
combineColumn(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials, int column,
              const AggregateCombine &combining, const arrow::Field &field, const Groups &groups) {
  std::vector<CType> running(groups.count, CType{});
  // A byte a group rather than a bit, because the flag is read and written
  // a group at a time in no order, which a bitmap pays for in masking and
  // in a read before every write.
  std::vector<char> seen(groups.count, 0);
  for (auto [partial, rows] : llvm::zip_equal(partials, groups.partialGroupRows)) {
    const arrow::Array &values = *partial->column(column);
    const CType *elements = values.data()->GetValues<CType>(1);
    for (int64_t row = 0; row < values.length(); ++row) {
      // A call that saw no rows left a NULL behind, and a NULL is not a
      // value: it moves neither the running total nor the flag.
      if (values.IsNull(row))
        continue;

      int64_t group = rows[row];
      CType value = elements[row];
      if (!seen[group]) {
        running[group] = value;
        seen[group] = 1;
        continue;
      }
      running[group] = combining.combine(running[group], value);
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
                const AggregateCombine &combining, const arrow::Field &field,
                const Groups &groups) {
  switch (field.type()->id()) {
  case arrow::Type::INT8:
    return combineColumn<int8_t>(partials, column, combining, field, groups);
  case arrow::Type::INT16:
    return combineColumn<int16_t>(partials, column, combining, field, groups);
  case arrow::Type::INT32:
  case arrow::Type::DATE32:
  case arrow::Type::DECIMAL32:
    return combineColumn<int32_t>(partials, column, combining, field, groups);
  case arrow::Type::INT64:
  case arrow::Type::TIMESTAMP:
  case arrow::Type::DECIMAL64:
    return combineColumn<int64_t>(partials, column, combining, field, groups);
  // Arrow's 128-bit decimal is its low word first, as an __int128 is on
  // every machine Meld targets.
  case arrow::Type::DECIMAL128:
    return combineColumn<__int128>(partials, column, combining, field, groups);
  case arrow::Type::FLOAT:
    return combineColumn<float>(partials, column, combining, field, groups);
  case arrow::Type::DOUBLE:
    return combineColumn<double>(partials, column, combining, field, groups);
  default:
    return arrow::Status::NotImplemented("no combining for ", field.type()->ToString());
  }
}

} // namespace

arrow::Result<std::shared_ptr<arrow::Array>> mlir::meld::averageOf(const arrow::Array &sums,
                                                                   const arrow::Array &counts,
                                                                   const arrow::Field &field) {
  ARROW_RETURN_NOT_OK(initializeCompute());

  // A group that counted nothing has no average, and dividing by its
  // count is how that has to be said rather than something to say it
  // around: an integer divided by zero is not a value a machine hands
  // back at all. Arrow's division answers NULL wherever either side is
  // NULL, so a count of zero is made one, and the row Arrow skips is
  // exactly the row with no average to work out.
  arrow::Datum none(arrow::MakeScalar(static_cast<int64_t>(0)));
  ARROW_ASSIGN_OR_RAISE(arrow::Datum counted,
                        compute::CallFunction("not_equal", {arrow::Datum(counts), none}));
  ARROW_ASSIGN_OR_RAISE(arrow::Datum divisor,
                        compute::IfElse(counted, arrow::Datum(counts),
                                        arrow::Datum(arrow::MakeNullScalar(counts.type()))));

  // The quotient is taken in the type the totals were added up in, which
  // is wider than the average answers in, and is narrowed once it is a
  // quotient. Nothing is lost by the narrowing that the type could have
  // held: an average of values of a type lies between the least and the
  // greatest of them.
  //
  // The exception is a sum of decimals, whose average is a float: the sum
  // is exact, and it is only the quotient that rounds, so the sum is made
  // a float first and the division is a float's.
  arrow::Datum dividend(sums);
  if (arrow::is_decimal(sums.type_id())) {
    ARROW_ASSIGN_OR_RAISE(dividend, compute::Cast(dividend, arrow::float64()));
  }
  ARROW_ASSIGN_OR_RAISE(arrow::Datum quotient, compute::Divide(dividend, divisor));
  ARROW_ASSIGN_OR_RAISE(arrow::Datum averaged, compute::Cast(quotient, field.type()));
  return averaged.make_array();
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>>
mlir::meld::combinePartials(ArrayRef<std::shared_ptr<arrow::RecordBatch>> partials,
                            const Aggregation &aggregation,
                            const std::shared_ptr<arrow::Schema> &schema) {
  ARROW_ASSIGN_OR_RAISE(Groups groups, reducePartialGroups(partials, aggregation.keys, *schema));

  arrow::ArrayVector columns;
  columns.reserve(aggregation.keys + aggregation.measures.size());
  for (unsigned key = 0; key < aggregation.keys; ++key) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> built,
                          keyColumn(groups, key, *schema->field(key)));
    columns.push_back(std::move(built));
  }
  for (auto [measure, combining] : llvm::enumerate(aggregation.measures)) {
    int column = static_cast<int>(aggregation.keys + measure);
    ARROW_ASSIGN_OR_RAISE(
        std::shared_ptr<arrow::Array> combined,
        combineColumnOf(partials, column, *combining, *schema->field(column), groups));
    columns.push_back(std::move(combined));
  }
  return arrow::RecordBatch::Make(schema, groups.count, std::move(columns));
}
