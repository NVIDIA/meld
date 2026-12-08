//===- MeldAttrs.cpp - Attributes in the meld dialect -----------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Meld/IR/MeldAttrs.h"

#include "meld/Dialect/Meld/IR/MeldTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Format.h"

#include <cstdlib>
#include <limits>

using namespace mlir;
using namespace mlir::meld;

#define GET_ATTRDEF_CLASSES
#include "meld/Dialect/Meld/IR/MeldAttrs.cpp.inc"

//===----------------------------------------------------------------------===//
// The calendar
//===----------------------------------------------------------------------===//
//
// The proleptic Gregorian calendar, which is the one Substrait's `date` is
// counted in: its rules are applied to years before it was adopted too, so
// that every day has one count and no range of years is a special case.

namespace {

/// Where a date sits in the civil calendar.
struct CivilDate {
  int64_t year;
  unsigned month;
  unsigned day;
};

bool isLeapYear(int64_t year) { return year % 4 == 0 && (year % 100 != 0 || year % 400 == 0); }

unsigned daysInMonth(int64_t year, unsigned month) {
  constexpr unsigned lengths[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  if (month == 2 && isLeapYear(year))
    return 29;
  return lengths[month - 1];
}

/// The count of days from 1970-01-01 to `date`, which is negative before
/// it. March is taken as the start of the year, which puts the leap day
/// last and makes the length of a year-so-far the same in every year.
int64_t daysFromCivil(const CivilDate &date) {
  int64_t year = date.year - (date.month <= 2);
  // The 400-year cycle the calendar repeats on, and where the year sits
  // in it. 146097 is the number of days in one, and 719468 moves the
  // count from the cycle starting at 0000-03-01 to the epoch.
  int64_t era = (year >= 0 ? year : year - 399) / 400;
  auto yearOfEra = static_cast<unsigned>(year - era * 400);
  unsigned monthOfYear = date.month + (date.month > 2 ? -3 : 9);
  unsigned dayOfYear = (153 * monthOfYear + 2) / 5 + date.day - 1;
  unsigned dayOfEra = yearOfEra * 365 + yearOfEra / 4 - yearOfEra / 100 + dayOfYear;
  return era * 146097 + static_cast<int64_t>(dayOfEra) - 719468;
}

/// The inverse of `daysFromCivil`.
CivilDate civilFromDays(int64_t days) {
  days += 719468;
  int64_t era = (days >= 0 ? days : days - 146096) / 146097;
  auto dayOfEra = static_cast<unsigned>(days - era * 146097);
  unsigned yearOfEra = (dayOfEra - dayOfEra / 1460 + dayOfEra / 36524 - dayOfEra / 146096) / 365;
  unsigned dayOfYear = dayOfEra - (365 * yearOfEra + yearOfEra / 4 - yearOfEra / 100);
  unsigned monthOfYear = (5 * dayOfYear + 2) / 153;

  CivilDate date;
  date.day = dayOfYear - (153 * monthOfYear + 2) / 5 + 1;
  date.month = monthOfYear + (monthOfYear < 10 ? 3 : -9);
  date.year = static_cast<int64_t>(yearOfEra) + era * 400 + (date.month <= 2);
  return date;
}

/// Whether `text` is `count` digits and nothing else, which is what each
/// field of a date is. `getAsInteger` would also take a sign or a prefix.
bool isDigits(StringRef text, unsigned count) {
  return text.size() == count && llvm::all_of(text, llvm::isDigit);
}

} // namespace

std::optional<int32_t> mlir::meld::daysFromIsoDate(StringRef text) {
  // ISO 8601's expanded years: a year before 1 BC is signed, and one past
  // 9999 takes the digits it needs, as the days a date holds reach either.
  bool negative = text.consume_front("-");
  if (text.size() < 10 || text[text.size() - 6] != '-' || text[text.size() - 3] != '-')
    return std::nullopt;

  StringRef yearText = text.drop_back(6), monthText = text.take_back(5).take_front(2),
            dayText = text.take_back(2);
  // Nine digits are past any year the days reach, and few enough that the
  // count of them cannot overflow before it is checked.
  if (yearText.size() < 4 || yearText.size() > 9 || !isDigits(yearText, yearText.size()) ||
      (yearText.size() > 4 && yearText[0] == '0') || !isDigits(monthText, 2) ||
      !isDigits(dayText, 2))
    return std::nullopt;

  CivilDate date;
  if (yearText.getAsInteger(10, date.year) || monthText.getAsInteger(10, date.month) ||
      dayText.getAsInteger(10, date.day))
    return std::nullopt;
  if (negative)
    date.year = -date.year;

  // A day the month does not have is a date that does not exist, and the
  // calendar would otherwise roll it into the next month.
  if (date.month < 1 || date.month > 12 || date.day < 1 ||
      date.day > daysInMonth(date.year, date.month))
    return std::nullopt;

  int64_t days = daysFromCivil(date);
  if (days < std::numeric_limits<int32_t>::min() || days > std::numeric_limits<int32_t>::max())
    return std::nullopt;
  return static_cast<int32_t>(days);
}

std::string mlir::meld::isoDateFromDays(int32_t days) {
  CivilDate date = civilFromDays(days);
  std::string text;
  llvm::raw_string_ostream(text) << (date.year < 0 ? "-" : "")
                                 << llvm::format("%04lld-%02u-%02u",
                                                 static_cast<long long>(std::abs(date.year)),
                                                 date.month, date.day);
  return text;
}

//===----------------------------------------------------------------------===//
// DateAttr
//===----------------------------------------------------------------------===//

Type DateAttr::getType() const { return DateType::get(getContext()); }

Attribute DateAttr::parse(AsmParser &parser, Type) {
  std::string text;
  SMLoc loc = parser.getCurrentLocation();
  if (parser.parseLess() || parser.parseString(&text))
    return {};

  auto days = daysFromIsoDate(text);
  if (!days) {
    parser.emitError(loc) << "expected a date of the form YYYY-MM-DD, got '" << text << "'";
    return {};
  }
  if (parser.parseGreater())
    return {};
  return DateAttr::get(parser.getContext(), *days);
}

void DateAttr::print(AsmPrinter &printer) const {
  printer << "<\"" << isoDateFromDays(getDays()) << "\">";
}

//===----------------------------------------------------------------------===//
// DecimalAttr
//===----------------------------------------------------------------------===//

Attribute DecimalAttr::parse(AsmParser &parser, Type) {
  unsigned precision = 0;
  std::string text;
  SMLoc loc = parser.getCurrentLocation();
  if (parser.parseLess() || parser.parseInteger(precision) || parser.parseComma())
    return {};
  SMLoc textLoc = parser.getCurrentLocation();
  if (parser.parseString(&text) || parser.parseGreater())
    return {};

  // An optional minus, digits, and optionally a point and the digits of the scale.
  StringRef rest = text;
  bool negative = rest.consume_front("-");
  auto [whole, fraction] = rest.split('.');
  bool hasPoint = rest.contains('.');
  if (whole.empty() || !llvm::all_of(whole, llvm::isDigit) || (hasPoint && fraction.empty()) ||
      !llvm::all_of(fraction, llvm::isDigit)) {
    parser.emitError(textLoc) << "expected a decimal number such as \"-12.34\", got '" << text
                              << "'";
    return {};
  }

  auto scale = static_cast<unsigned>(fraction.size());
  auto type = DecimalType::getChecked([&] { return parser.emitError(loc); }, parser.getContext(),
                                      precision, scale);
  if (!type)
    return {};

  StringRef significant = whole.drop_while([](char c) { return c == '0'; });
  if (significant.size() > precision - scale) {
    parser.emitError(textLoc) << "'" << text << "' has more digits than !meld.decimal<" << precision
                              << ", " << scale << "> holds";
    return {};
  }

  // At most 38 digits, which fit in 127 bits, so the parse cannot overflow.
  llvm::APInt unscaled(type.getStorageWidth(), (whole + fraction).str(), /*radix=*/10);
  if (negative)
    unscaled.negate();
  return DecimalAttr::get(parser.getContext(), type, unscaled);
}

void DecimalAttr::print(AsmPrinter &printer) const {
  DecimalType type = getDecimalType();
  llvm::APInt unscaled = getUnscaled();
  bool negative = unscaled.isNegative();
  if (negative)
    unscaled.negate();
  llvm::SmallString<48> digits;
  unscaled.toStringUnsigned(digits, /*Radix=*/10);

  // At least one digit before the point, and exactly the scale's after it.
  unsigned scale = type.getScale();
  if (digits.size() <= scale)
    digits.insert(digits.begin(), scale + 1 - digits.size(), '0');
  std::string text = negative ? "-" : "";
  text += StringRef(digits).drop_back(scale);
  if (scale)
    text += "." + StringRef(digits).take_back(scale).str();
  printer << "<" << type.getPrecision() << ", \"" << text << "\">";
}

//===----------------------------------------------------------------------===//
// StringConstantAttr
//===----------------------------------------------------------------------===//

Type StringConstantAttr::getType() const { return StringType::get(getContext()); }

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

void MeldDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "meld/Dialect/Meld/IR/MeldAttrs.cpp.inc"
      >();
}
