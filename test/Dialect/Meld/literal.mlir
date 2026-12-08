// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// CHECK-LABEL: booleans
module @booleans {
  // CHECK: meld.literal true
  %true = meld.literal true
  // CHECK: meld.literal false
  %false = meld.literal false
}

// CHECK-LABEL: integers
module @integers {
  // CHECK: meld.literal 1 : i8
  %a = meld.literal 1 : i8
  // CHECK: meld.literal 2 : i16
  %b = meld.literal 2 : i16
  // CHECK: meld.literal 3 : i32
  %c = meld.literal 3 : i32
  // CHECK: meld.literal 24 : i64
  %d = meld.literal 24 : i64
  // CHECK: meld.literal -1 : i64
  %e = meld.literal -1 : i64
}

// CHECK-LABEL: floats
module @floats {
  // CHECK: meld.literal 5.000000e-02 : f64
  %low = meld.literal 0.05 : f64
  // CHECK: meld.literal 7.000000e-02 : f64
  %high = meld.literal 0.07 : f64
  // CHECK: meld.literal 2.400000e+01 : f64
  %limit = meld.literal 24.0 : f64
  // CHECK: meld.literal 1.500000e+00 : f32
  %f = meld.literal 1.5 : f32
}

// A date is written as the date, and held as the count of days from
// 1970-01-01 that `!meld.date` is.
// CHECK-LABEL: dates
module @dates {
  // CHECK: meld.literal #meld.date<"1994-01-01">
  %from = meld.literal #meld.date<"1994-01-01">
  // CHECK: meld.literal #meld.date<"1995-01-01">
  %to = meld.literal #meld.date<"1995-01-01">
  // CHECK: meld.literal #meld.date<"1970-01-01">
  %epoch = meld.literal #meld.date<"1970-01-01">
  // CHECK: meld.literal #meld.date<"1969-12-31">
  %before = meld.literal #meld.date<"1969-12-31">
  // The leap day a year the calendar's hundred-year rule skips does have.
  // CHECK: meld.literal #meld.date<"2000-02-29">
  %leap = meld.literal #meld.date<"2000-02-29">
  // The last day a date holds and its negation, which DuckDB reads as the
  // infinities, and the first day, one before that: a year past 9999 takes
  // the digits it needs, and one before 1 BC is signed.
  // CHECK: meld.literal #meld.date<"5881580-07-11">
  %last = meld.literal #meld.date<"5881580-07-11">
  // CHECK: meld.literal #meld.date<"-5877641-06-24">
  %negated = meld.literal #meld.date<"-5877641-06-24">
  // CHECK: meld.literal #meld.date<"-5877641-06-23">
  %first = meld.literal #meld.date<"-5877641-06-23">
  // CHECK: meld.literal #meld.date<"-0001-12-31">
  %bc = meld.literal #meld.date<"-0001-12-31">
  // CHECK: meld.literal #meld.date<"0000-01-01">
  %zero = meld.literal #meld.date<"0000-01-01">
}

// A decimal is written as its precision and its value, with as many digits
// after the point as its scale, which is where the scale is read from.
// CHECK-LABEL: decimals
module @decimals {
  // CHECK: meld.literal #meld.decimal<15, "0.06">
  %discount = meld.literal #meld.decimal<15, "0.06">
  // CHECK: meld.literal #meld.decimal<15, "24.00">
  %quantity = meld.literal #meld.decimal<15, "24.00">
  // CHECK: meld.literal #meld.decimal<4, "-1.25">
  %negative = meld.literal #meld.decimal<4, "-1.25">
  // Leading zeros are no digits of the value.
  // CHECK: meld.literal #meld.decimal<3, "1.5">
  %padded = meld.literal #meld.decimal<3, "001.5">
  // CHECK: meld.literal #meld.decimal<5, "0.00005">
  %small = meld.literal #meld.decimal<5, "0.00005">
  // CHECK: meld.literal #meld.decimal<1, "7">
  %whole = meld.literal #meld.decimal<1, "7">
  // Held in 128 bits, past what 64 do.
  // CHECK: meld.literal #meld.decimal<38, "-12345678901234567890123456789.012345678">
  %wide = meld.literal #meld.decimal<38, "-12345678901234567890123456789.012345678">
}

// A string is written as the string and nothing else. Which domain's codes
// it will be compared against is not written here, and the code it stands
// for in that domain depends on the dictionary bound to it.
// CHECK-LABEL: strings
module @strings {
  // CHECK: meld.literal #meld.string<"ALGERIA">
  %algeria = meld.literal #meld.string<"ALGERIA">
  // CHECK: meld.literal #meld.string<"">
  %empty = meld.literal #meld.string<"">
}

// NULL is its own operation, at whatever nullable type it stands in for.
// CHECK-LABEL: nulls
module @nulls {
  // CHECK: meld.null : !meld.nullable<f64>
  %a = meld.null : !meld.nullable<f64>
  // CHECK: meld.null : !meld.nullable<i1>
  %b = meld.null : !meld.nullable<i1>
  // CHECK: meld.null : !meld.nullable<!meld.date>
  %c = meld.null : !meld.nullable<!meld.date>
}
