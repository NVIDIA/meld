//===- ArrowTable.cpp - Relations as Arrow tables ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/ArrowTable.h"

#include "meld/Execution/ArrowCompute.h"
#include "meld/Support/Fatal.h"

#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/csv/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>

using namespace mlir;
using namespace mlir::meld;

namespace compute = arrow::compute;

namespace {

arrow::TimeUnit::type toArrowTimeUnit(meld::TimeUnit unit) {
  switch (unit) {
  case meld::TimeUnit::Second:
    return arrow::TimeUnit::SECOND;
  case meld::TimeUnit::Millisecond:
    return arrow::TimeUnit::MILLI;
  case meld::TimeUnit::Microsecond:
    return arrow::TimeUnit::MICRO;
  case meld::TimeUnit::Nanosecond:
    return arrow::TimeUnit::NANO;
  }
  llvm_unreachable("unhandled time unit");
}

std::string describe(Type type) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  stream << type;
  return text;
}

} // namespace

arrow::Result<std::shared_ptr<arrow::DataType>> mlir::meld::toArrowType(Type fieldType) {
  if (auto nullableType = dyn_cast<NullableType>(fieldType))
    fieldType = nullableType.getValueType();

  if (auto intType = dyn_cast<IntegerType>(fieldType)) {
    switch (intType.getWidth()) {
    case 1:
      return arrow::boolean();
    case 8:
      return arrow::int8();
    case 16:
      return arrow::int16();
    case 32:
      return arrow::int32();
    case 64:
      return arrow::int64();
    default:
      break;
    }
  }
  if (isa<Float32Type>(fieldType))
    return arrow::float32();
  if (isa<Float64Type>(fieldType))
    return arrow::float64();
  if (isa<DateType>(fieldType))
    return arrow::date32();
  if (auto timestampType = dyn_cast<TimestampType>(fieldType))
    return arrow::timestamp(toArrowTimeUnit(timestampType.getUnit()));
  if (isa<VarcharType>(fieldType))
    return arrow::utf8();
  // Dictionary-encoded string columns are represented as integer columns.
  if (isa<DictStringType>(fieldType))
    return arrow::int32();
  if (auto decimalType = dyn_cast<DecimalType>(fieldType)) {
    int32_t precision = static_cast<int32_t>(decimalType.getPrecision());
    int32_t scale = static_cast<int32_t>(decimalType.getScale());
    switch (decimalType.getStorageWidth()) {
    case 32:
      return arrow::decimal32(precision, scale);
    case 64:
      return arrow::decimal64(precision, scale);
    default:
      return arrow::decimal128(precision, scale);
    }
  }

  return arrow::Status::NotImplemented("no Arrow type for ", describe(fieldType));
}

arrow::Result<std::shared_ptr<arrow::Schema>> mlir::meld::toArrowSchema(RelationType relationType,
                                                                        ArrayRef<StringRef> names) {
  auto fieldTypes = relationType.getFieldTypes();
  if (names.size() != fieldTypes.size())
    fatal(Twine("got ") + Twine(names.size()) + " names for " + Twine(fieldTypes.size()) +
          " fields");

  arrow::FieldVector fields;
  fields.reserve(fieldTypes.size());
  for (auto [name, fieldType] : llvm::zip_equal(names, fieldTypes)) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::DataType> arrowType, toArrowType(fieldType));
    fields.push_back(
        arrow::field(std::string(name), std::move(arrowType), isa<NullableType>(fieldType)));
  }
  return arrow::schema(std::move(fields));
}

std::shared_ptr<arrow::Table>
mlir::meld::selectColumns(const arrow::Table &table, const std::shared_ptr<arrow::Schema> &schema,
                          const Twine &source) {
  arrow::ChunkedArrayVector selected;
  selected.reserve(schema->num_fields());
  std::string reading = ("reading " + source + ": ").str();

  for (const auto &expected : schema->fields()) {
    int index = table.schema()->GetFieldIndex(expected->name());
    if (index < 0)
      fatal(Twine(reading) + "the plan reads a column '" + expected->name() +
            "' the table does not have");

    const auto &found = table.field(index);
    if (!found->type()->Equals(*expected->type()))
      fatal(Twine(reading) + "the plan reads '" + expected->name() + "' as " +
            expected->type()->ToString() + " and the table has it as " + found->type()->ToString());

    const auto &column = table.column(index);
    if (!expected->nullable() && column->null_count() != 0)
      fatal(Twine(reading) + "the plan reads column '" + expected->name() +
            "' as a type with no NULLs, and it has " + Twine(column->null_count()) + " of them");

    selected.push_back(column);
  }

  return arrow::Table::Make(schema, std::move(selected), table.num_rows());
}

namespace {

/// Reads a CSV file whose columns are those of `schema`, in that order. The
/// plan has already said what the types are, so the reader is told rather
/// than left to guess them.
arrow::Result<std::shared_ptr<arrow::Table>>
readCsvTable(const std::string &path, const std::shared_ptr<arrow::Schema> &schema) {
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::io::ReadableFile> file,
                        arrow::io::ReadableFile::Open(path));

  // Arrow parses no decimal narrower than 128 bits out of text, so a
  // narrower decimal column is read as a decimal128 of the same precision
  // and narrowed after, which loses nothing.
  auto narrower = [](const arrow::DataType &type) {
    return type.id() == arrow::Type::DECIMAL32 || type.id() == arrow::Type::DECIMAL64;
  };
  arrow::csv::ConvertOptions convertOptions = arrow::csv::ConvertOptions::Defaults();
  // An empty field is a NULL of a string column too, as it is of any other.
  convertOptions.strings_can_be_null = true;
  for (const auto &field : schema->fields()) {
    std::shared_ptr<arrow::DataType> parsed = field->type();
    if (narrower(*parsed)) {
      const auto &decimal = static_cast<const arrow::DecimalType &>(*parsed);
      parsed = arrow::decimal128(decimal.precision(), decimal.scale());
    }
    convertOptions.column_types[field->name()] = std::move(parsed);
  }

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::csv::TableReader> reader,
                        arrow::csv::TableReader::Make(arrow::io::default_io_context(), file,
                                                      arrow::csv::ReadOptions::Defaults(),
                                                      arrow::csv::ParseOptions::Defaults(),
                                                      convertOptions));

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> table, reader->Read());

  for (const auto &field : schema->fields()) {
    int index = table->schema()->GetFieldIndex(field->name());
    if (!narrower(*field->type()) || index < 0)
      continue;
    ARROW_RETURN_NOT_OK(initializeCompute());
    ARROW_ASSIGN_OR_RAISE(arrow::Datum narrowed,
                          compute::Cast(table->column(index), field->type()));
    ARROW_ASSIGN_OR_RAISE(table, table->SetColumn(index, arrow::field(field->name(), field->type()),
                                                  narrowed.chunked_array()));
  }
  return selectColumns(*table, schema, path);
}

arrow::Result<std::shared_ptr<arrow::Table>>
readIpcTable(const std::string &path, const std::shared_ptr<arrow::Schema> &schema) {
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::io::ReadableFile> file,
                        arrow::io::ReadableFile::Open(path));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ipc::RecordBatchFileReader> reader,
                        arrow::ipc::RecordBatchFileReader::Open(file));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> table, reader->ToTable());
  return selectColumns(*table, schema, path);
}

} // namespace

arrow::Result<std::shared_ptr<arrow::Table>>
mlir::meld::readTable(StringRef path, const std::shared_ptr<arrow::Schema> &schema) {
  if (path.ends_with(".arrow"))
    return readIpcTable(std::string(path), schema);
  return readCsvTable(std::string(path), schema);
}

arrow::Status mlir::meld::writeTable(StringRef path, const arrow::Table &table) {
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::io::FileOutputStream> file,
                        arrow::io::FileOutputStream::Open(std::string(path)));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ipc::RecordBatchWriter> writer,
                        arrow::ipc::MakeFileWriter(file, table.schema()));
  ARROW_RETURN_NOT_OK(writer->WriteTable(table));
  ARROW_RETURN_NOT_OK(writer->Close());
  return file->Close();
}

std::optional<int32_t> mlir::meld::valueBytesOf(const arrow::DataType &type) {
  switch (type.id()) {
  case arrow::Type::BOOL:
    return 0;
  case arrow::Type::INT8:
    return 1;
  case arrow::Type::INT16:
    return 2;
  case arrow::Type::INT32:
  case arrow::Type::DATE32:
  case arrow::Type::FLOAT:
  case arrow::Type::DECIMAL32:
    return 4;
  case arrow::Type::INT64:
  case arrow::Type::TIMESTAMP:
  case arrow::Type::DOUBLE:
  case arrow::Type::DECIMAL64:
    return 8;
  case arrow::Type::DECIMAL128:
    return 16;
  case arrow::Type::FIXED_SIZE_BINARY:
    return static_cast<const arrow::FixedSizeBinaryType &>(type).byte_width();
  default:
    return std::nullopt;
  }
}

arrow::Result<std::shared_ptr<arrow::ArrayData>>
mlir::meld::allocateColumn(const arrow::Field &field, int64_t rows) {
  std::shared_ptr<arrow::Buffer> values;
  // A boolean column is a bitmap rather than an array of elements, which
  // is how the generated code reads one too.
  if (field.type()->id() == arrow::Type::BOOL) {
    ARROW_ASSIGN_OR_RAISE(values, arrow::AllocateEmptyBitmap(rows));
  } else {
    const auto &fixedWidth = static_cast<const arrow::FixedWidthType &>(*field.type());
    ARROW_ASSIGN_OR_RAISE(values, arrow::AllocateBuffer(arrow::bit_util::BytesForBits(
                                      static_cast<int64_t>(fixedWidth.bit_width()) * rows)));
  }

  std::shared_ptr<arrow::Buffer> validity;
  if (field.nullable()) {
    ARROW_ASSIGN_OR_RAISE(validity, arrow::AllocateEmptyBitmap(rows));
  }

  return arrow::ArrayData::Make(field.type(), rows, {std::move(validity), std::move(values)});
}
