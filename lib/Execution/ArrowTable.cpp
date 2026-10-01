//===- ArrowTable.cpp - Relations as Arrow tables ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/ArrowTable.h"

#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>
#include <arrow/csv/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>

using namespace mlir;
using namespace mlir::meld;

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

  return arrow::Status::NotImplemented("no Arrow type for ", describe(fieldType));
}

arrow::Result<std::shared_ptr<arrow::Schema>> mlir::meld::toArrowSchema(RelationType relationType,
                                                                        ArrayRef<StringRef> names) {
  ArrayRef<Type> fieldTypes = relationType.getFieldTypes();
  if (names.size() != fieldTypes.size())
    return arrow::Status::Invalid("got ", names.size(), " names for ", fieldTypes.size(),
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

namespace {

/// Picks the columns `schema` names out of `table`, in the order it names
/// them, and returns them under that schema.
///
/// A scan names the columns it reads, which is Substrait's projection into
/// the scan, so a file is free to hold more columns and to hold them in
/// another order. Types have to agree. Nullability is checked against the
/// values rather than against the file's own schema, because a CSV reader
/// marks every column nullable whatever the file holds: where the plan
/// promises a column has no NULLs, the promise is what is tested.
arrow::Result<std::shared_ptr<arrow::Table>>
selectSchema(const arrow::Table &table, const std::shared_ptr<arrow::Schema> &schema) {
  arrow::ChunkedArrayVector selected;
  selected.reserve(schema->num_fields());

  for (const std::shared_ptr<arrow::Field> &expected : schema->fields()) {
    int index = table.schema()->GetFieldIndex(expected->name());
    if (index < 0)
      return arrow::Status::Invalid("the plan reads a column '", expected->name(),
                                    "' the file does not have");

    const std::shared_ptr<arrow::Field> &found = table.field(index);
    if (!found->type()->Equals(*expected->type()))
      return arrow::Status::Invalid("read '", expected->name(), "' as ", found->type()->ToString(),
                                    " where the plan expects ", expected->type()->ToString());

    const std::shared_ptr<arrow::ChunkedArray> &column = table.column(index);
    if (!expected->nullable() && column->null_count() != 0)
      return arrow::Status::Invalid("the plan reads column '", expected->name(),
                                    "' as a type with no NULLs, and the file has ",
                                    column->null_count(), " of them");

    selected.push_back(column);
  }

  return arrow::Table::Make(schema, std::move(selected), table.num_rows());
}

/// Reads a CSV file whose columns are those of `schema`, in that order. The
/// plan has already said what the types are, so the reader is told rather
/// than left to guess them.
arrow::Result<std::shared_ptr<arrow::Table>>
readCsvTable(const std::string &path, const std::shared_ptr<arrow::Schema> &schema) {
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::io::ReadableFile> file,
                        arrow::io::ReadableFile::Open(path));

  arrow::csv::ConvertOptions convertOptions = arrow::csv::ConvertOptions::Defaults();
  for (const std::shared_ptr<arrow::Field> &field : schema->fields())
    convertOptions.column_types[field->name()] = field->type();

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::csv::TableReader> reader,
                        arrow::csv::TableReader::Make(arrow::io::default_io_context(), file,
                                                      arrow::csv::ReadOptions::Defaults(),
                                                      arrow::csv::ParseOptions::Defaults(),
                                                      convertOptions));

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> table, reader->Read());
  return selectSchema(*table, schema);
}

arrow::Result<std::shared_ptr<arrow::Table>>
readIpcTable(const std::string &path, const std::shared_ptr<arrow::Schema> &schema) {
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::io::ReadableFile> file,
                        arrow::io::ReadableFile::Open(path));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::ipc::RecordBatchFileReader> reader,
                        arrow::ipc::RecordBatchFileReader::Open(file));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> table, reader->ToTable());
  return selectSchema(*table, schema);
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
    return 4;
  case arrow::Type::INT64:
  case arrow::Type::TIMESTAMP:
  case arrow::Type::DOUBLE:
    return 8;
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
