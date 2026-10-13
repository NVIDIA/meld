//===- SubstraitTypes.cpp - Substrait's types and literals ------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "SubstraitTypes.h"

#include "meld/Dialect/Meld/IR/MeldAttrs.h"
#include "meld/Dialect/Meld/IR/MeldTypes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/Support/Base64.h"

#include <limits>

using namespace llvm;
using namespace mlir;

namespace {

/// Substrait's `Type.Nullability`. Protobuf omits `UNSPECIFIED`, which a
/// plan should not be using, and which is read as the stricter of the two
/// so that a plan saying nothing does not quietly gain a NULL.
bool isNullable(const json::Object &parameters) {
  std::optional<StringRef> nullability = parameters.getString("nullability");
  return nullability && *nullability == "NULLABILITY_NULLABLE";
}

/// Substrait states a `precision_timestamp` by the number of fractional
/// decimal digits it carries, which is what the dialect's unit is numbered
/// by too.
std::optional<meld::TimeUnit> timeUnitOf(int64_t precision) {
  switch (precision) {
  case 0:
    return meld::TimeUnit::Second;
  case 3:
    return meld::TimeUnit::Millisecond;
  case 6:
    return meld::TimeUnit::Microsecond;
  case 9:
    return meld::TimeUnit::Nanosecond;
  default:
    return std::nullopt;
  }
}

/// The one key a Substrait `oneof` is written with, which is how its arm is
/// known. An object with no key or several is not one.
Expected<StringRef> soleKey(const json::Object &object, const Twine &what) {
  if (object.size() != 1)
    return meldsql::fail(what + ": expected exactly one field to be set, got " +
                         Twine(object.size()));
  return StringRef(object.begin()->first);
}

/// A decimal literal's unscaled value: sixteen bytes of two's complement,
/// least significant first, which protobuf carries as base64.
Expected<APInt> decodeDecimal(StringRef encoded) {
  std::vector<char> bytes;
  if (Error error = decodeBase64(encoded, bytes))
    return std::move(error);
  if (bytes.size() != 16)
    return meldsql::fail("a decimal literal holds sixteen bytes, got " + Twine(bytes.size()));

  uint64_t words[2] = {0, 0};
  for (unsigned index = 0; index != 16; ++index)
    words[index / 8] |= static_cast<uint64_t>(static_cast<unsigned char>(bytes[index]))
                        << (8 * (index % 8));
  return APInt(128, words);
}

/// What a decimal literal is worth, which is its unscaled value moved by
/// its scale. Reading it as a double is lossy beyond fifteen digits or so,
/// and is what the dialect can hold: it has no decimal type, and a planner
/// writes a decimal literal only where it is about to be cast to one the
/// dialect does have.
Expected<double> decimalValue(const json::Object &decimal) {
  std::optional<StringRef> encoded = decimal.getString("value");
  if (!encoded)
    return meldsql::fail("a decimal literal has no value");

  Expected<APInt> unscaled = decodeDecimal(*encoded);
  if (!unscaled)
    return unscaled.takeError();

  int64_t scale = decimal.getInteger("scale").value_or(0);
  double value = unscaled->roundToDouble(/*isSigned=*/true);
  for (int64_t digit = 0; digit != scale; ++digit)
    value /= 10.0;
  return value;
}

/// Substrait's `date` literal, which is the count of days from 1970-01-01
/// that the dialect's attribute holds too.
Expected<TypedAttr> dateOfDays(const json::Value &value, Builder &builder) {
  std::optional<int64_t> days = meldsql::readInteger(value);
  if (!days)
    return meldsql::fail("a date literal is not a count of days");
  if (*days < std::numeric_limits<int32_t>::min() || *days > std::numeric_limits<int32_t>::max())
    return meldsql::fail("a date literal of " + Twine(*days) +
                         " days from the epoch is outside the range a date holds");
  return cast<TypedAttr>(meld::DateAttr::get(builder.getContext(), static_cast<int32_t>(*days)));
}

/// A date a planner wrote as text and cast into place, which is how
/// `DATE '1994-01-01'` reaches a plan.
Expected<TypedAttr> dateOfText(const json::Value &value, Builder &builder) {
  std::optional<StringRef> text = value.getAsString();
  if (!text)
    return meldsql::fail("a string literal is not a string");
  std::optional<int32_t> days = meld::daysFromIsoDate(*text);
  if (!days)
    return meldsql::fail("'" + *text +
                         "' is cast to a date, and is not a date of the form YYYY-MM-DD");
  return cast<TypedAttr>(meld::DateAttr::get(builder.getContext(), *days));
}

/// A string constant, which is the text and no more: which domain's
/// strings it is one of is settled by what it is compared against, and
/// that is not here.
Expected<TypedAttr> stringConstant(const json::Value &value, Builder &builder) {
  std::optional<StringRef> text = value.getAsString();
  if (!text)
    return meldsql::fail("a string literal is not a string");
  return cast<TypedAttr>(meld::StringConstantAttr::get(builder.getContext(), *text));
}

/// A floating-point literal, whose special values protobuf writes as the
/// strings JSON has no numbers for.
Expected<double> floatValue(const json::Value &value, const Twine &what) {
  if (std::optional<double> number = value.getAsNumber())
    return *number;
  if (std::optional<StringRef> text = value.getAsString()) {
    if (*text == "NaN")
      return std::numeric_limits<double>::quiet_NaN();
    if (*text == "Infinity")
      return std::numeric_limits<double>::infinity();
    if (*text == "-Infinity")
      return -std::numeric_limits<double>::infinity();
  }
  return meldsql::fail(what + ": not a number");
}

} // namespace

//===----------------------------------------------------------------------===//
// Reading JSON
//===----------------------------------------------------------------------===//

std::optional<int64_t> meldsql::readInteger(const json::Value &value) {
  if (std::optional<int64_t> number = value.getAsInteger())
    return number;
  // Protobuf writes a 64-bit integer as a string, because JSON's numbers
  // cannot hold every one of them.
  if (std::optional<StringRef> text = value.getAsString()) {
    int64_t parsed = 0;
    if (!text->getAsInteger(10, parsed))
      return parsed;
  }
  return std::nullopt;
}

std::optional<unsigned> meldsql::readFieldIndex(const json::Object &structField) {
  const json::Value *field = structField.get("field");
  if (!field)
    return 0;
  std::optional<int64_t> index = readInteger(*field);
  if (!index || *index < 0)
    return std::nullopt;
  return static_cast<unsigned>(*index);
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

Expected<Type> meldsql::importType(const json::Object &type, Builder &builder,
                                   StringRef codeDomain) {
  Expected<StringRef> kind = soleKey(type, "a type");
  if (!kind)
    return kind.takeError();

  const json::Object *parameters = type.getObject(*kind);
  if (!parameters)
    return fail("the type '" + *kind + "' has no parameters");

  Type valueType;
  if (*kind == "bool")
    valueType = builder.getI1Type();
  else if (*kind == "i8")
    valueType = builder.getI8Type();
  else if (*kind == "i16")
    valueType = builder.getI16Type();
  else if (*kind == "i32")
    valueType = builder.getI32Type();
  else if (*kind == "i64")
    valueType = builder.getI64Type();
  else if (*kind == "fp32")
    valueType = builder.getF32Type();
  else if (*kind == "fp64")
    valueType = builder.getF64Type();
  else if (*kind == "date")
    valueType = meld::DateType::get(builder.getContext());
  else if (*kind == "timestamp")
    // Substrait's deprecated `timestamp` is microseconds, and is what a
    // producer that has not moved to `precision_timestamp` still writes.
    valueType = meld::TimestampType::get(builder.getContext(), meld::TimeUnit::Microsecond);
  else if (*kind == "precisionTimestamp") {
    int64_t precision = parameters->getInteger("precision").value_or(0);
    std::optional<meld::TimeUnit> unit = timeUnitOf(precision);
    if (!unit)
      return fail("a timestamp of " + Twine(precision) +
                  " fractional digits is not one of the resolutions Meld has");
    valueType = meld::TimestampType::get(builder.getContext(), *unit);
  } else if (*kind == "string") {
    // A column of strings is a column of codes, and the catalog says of
    // which domain. Anywhere else a string is a constant, of no domain
    // until it is compared against a column.
    valueType = codeDomain.empty() ? Type(meld::StringType::get(builder.getContext()))
                                   : meld::DictStringType::get(builder.getContext(), codeDomain);
  } else {
    return fail("Meld has no type for Substrait's '" + *kind + "'");
  }

  // A string constant is not a column, so there is no NULL for it to be:
  // a producer that writes a comparison's string as a cast to a nullable
  // `string` is saying nothing the dialect has a second spelling for.
  if (!isNullable(*parameters) || isa<meld::StringType>(valueType))
    return valueType;
  return meld::NullableType::get(builder.getContext(), valueType);
}

Type meldsql::valueTypeOf(Type type) {
  if (auto nullableType = dyn_cast<meld::NullableType>(type))
    return nullableType.getValueType();
  return type;
}

Expected<Type> meldsql::nullTypeOf(Type type) {
  Type valueType = valueTypeOf(type);
  if (isa<meld::StringType>(valueType))
    return fail("a NULL of text, and the only string Meld has is a constant compared "
                "against a column of codes, which NULL is not");
  return Type(meld::NullableType::get(type.getContext(), valueType));
}

//===----------------------------------------------------------------------===//
// Literals
//===----------------------------------------------------------------------===//

bool meldsql::isNullLiteral(const json::Object &literal) { return literal.get("null") != nullptr; }

namespace {

/// The arm of a literal, with the bookkeeping fields that may sit beside it
/// skipped. `nullable` is one of them: a literal that is not NULL means the
/// same whether or not its type admits one, and the dialect holds only the
/// one spelling.
Expected<std::pair<StringRef, const json::Value *>> literalArm(const json::Object &literal) {
  constexpr StringRef bookkeeping[] = {"nullable", "typeVariationReference"};

  StringRef found;
  const json::Value *value = nullptr;
  for (const auto &entry : literal) {
    StringRef key(entry.first);
    if (is_contained(bookkeeping, key))
      continue;
    if (value)
      return meldsql::fail("a literal sets both '" + found + "' and '" + key + "'");
    found = key;
    value = &entry.second;
  }
  if (!value)
    return meldsql::fail("a literal sets no value");
  return std::pair{found, value};
}

} // namespace

Expected<TypedAttr> meldsql::importLiteral(const json::Object &literal, Builder &builder) {
  Expected<std::pair<StringRef, const json::Value *>> arm = literalArm(literal);
  if (!arm)
    return arm.takeError();
  auto [kind, value] = *arm;

  auto integerOf = [&](unsigned width) -> Expected<TypedAttr> {
    std::optional<int64_t> number = readInteger(*value);
    if (!number)
      return fail("the literal '" + kind + "' is not an integer");
    return cast<TypedAttr>(builder.getIntegerAttr(builder.getIntegerType(width), *number));
  };

  if (kind == "boolean") {
    std::optional<bool> boolean = value->getAsBoolean();
    if (!boolean)
      return fail("a boolean literal is not a boolean");
    return cast<TypedAttr>(builder.getBoolAttr(*boolean));
  }
  if (kind == "i8")
    return integerOf(8);
  if (kind == "i16")
    return integerOf(16);
  if (kind == "i32")
    return integerOf(32);
  if (kind == "i64")
    return integerOf(64);
  if (kind == "fp32" || kind == "fp64") {
    Expected<double> number = floatValue(*value, "the literal '" + kind + "'");
    if (!number)
      return number.takeError();
    if (kind == "fp32")
      return cast<TypedAttr>(builder.getF32FloatAttr(static_cast<float>(*number)));
    return cast<TypedAttr>(builder.getF64FloatAttr(*number));
  }
  if (kind == "date")
    return dateOfDays(*value, builder);

  if (kind == "string")
    return stringConstant(*value, builder);

  // A timestamp and a decimal are values the dialect has no attribute to
  // hold. Saying so is better than approximating, since a timestamp read
  // as the integer it is stored as would compare against a timestamp
  // column and silently mean another instant.
  return fail("Meld has no literal of Substrait's '" + kind + "'");
}

Expected<TypedAttr> meldsql::importLiteralAs(const json::Object &literal, Type target,
                                             Builder &builder) {
  Expected<std::pair<StringRef, const json::Value *>> arm = literalArm(literal);
  if (!arm)
    return arm.takeError();
  auto [kind, value] = *arm;

  Type valueType = valueTypeOf(target);

  if (auto floatType = dyn_cast<FloatType>(valueType)) {
    double number = 0.0;
    if (kind == "fp32" || kind == "fp64") {
      Expected<double> read = floatValue(*value, "the literal '" + kind + "'");
      if (!read)
        return read.takeError();
      number = *read;
    } else if (kind == "decimal") {
      const json::Object *decimal = value->getAsObject();
      if (!decimal)
        return fail("a decimal literal is not an object");
      Expected<double> read = decimalValue(*decimal);
      if (!read)
        return read.takeError();
      number = *read;
    } else if (kind.starts_with("i") && kind != "intervalYear" && kind != "intervalDay") {
      std::optional<int64_t> integer = readInteger(*value);
      if (!integer)
        return TypedAttr();
      number = static_cast<double>(*integer);
    } else {
      return TypedAttr();
    }

    if (floatType.isF32())
      return cast<TypedAttr>(builder.getF32FloatAttr(static_cast<float>(number)));
    return cast<TypedAttr>(builder.getF64FloatAttr(number));
  }

  if (auto integerType = dyn_cast<IntegerType>(valueType)) {
    if (kind == "boolean") {
      if (integerType.getWidth() != 1)
        return TypedAttr();
      std::optional<bool> boolean = value->getAsBoolean();
      if (!boolean)
        return fail("a boolean literal is not a boolean");
      return cast<TypedAttr>(builder.getBoolAttr(*boolean));
    }
    if (kind != "i8" && kind != "i16" && kind != "i32" && kind != "i64")
      return TypedAttr();
    std::optional<int64_t> integer = readInteger(*value);
    if (!integer)
      return TypedAttr();
    // A conversion that does not fit is a narrowing cast, whose failure
    // behaviour the plan states and this would throw away.
    APInt widened(64, static_cast<uint64_t>(*integer), /*isSigned=*/true);
    if (widened.getSignificantBits() > integerType.getWidth())
      return TypedAttr();
    return cast<TypedAttr>(
        builder.getIntegerAttr(integerType, widened.trunc(integerType.getWidth())));
  }

  if (isa<meld::StringType>(valueType)) {
    if (kind != "string")
      return TypedAttr();
    return stringConstant(*value, builder);
  }

  if (isa<meld::DateType>(valueType)) {
    // Support both the text and the count format.
    // The latter results from folding casts away.
    if (kind == "string")
      return dateOfText(*value, builder);
    if (kind == "date")
      return dateOfDays(*value, builder);
    return TypedAttr();
  }

  // A timestamp, which has no attribute to be folded into.
  return TypedAttr();
}
