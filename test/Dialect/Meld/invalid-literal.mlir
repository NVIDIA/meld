// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// Integer widths Substrait has no spelling for are not literal types either.
// expected-error @+1 {{result #0 must be a Meld scalar type, or a string constant, but got 'i7'}}
%a = meld.literal 3 : i7

// -----

// expected-error @+1 {{result #0 must be a Meld scalar type, or a string constant, but got 'index'}}
%a = meld.literal 3 : index

// -----

// expected-error @+1 {{result #0 must be a Meld scalar type, or a string constant, but got 'si32'}}
%a = meld.literal 3 : si32

// -----

// expected-error @+1 {{result #0 must be a Meld scalar type, or a string constant, but got 'f16'}}
%a = meld.literal 3.0 : f16

// -----

// A nullable literal would be a second spelling of the same value. There is
// no attribute for one to begin with: an integer attribute's type has to be
// an integer type.
// expected-error @+1 {{integer literal not valid for specified type}}
%a = meld.literal 3 : !meld.nullable<i64>

// -----

// A date is read in one spelling only. Reading '03-04-1994' leniently would
// be choosing between the third of April and the fourth of March.
// expected-error @+1 {{expected a date of the form YYYY-MM-DD, got '03-04-1994'}}
%a = meld.literal #meld.date<"03-04-1994">

// -----

// expected-error @+1 {{expected a date of the form YYYY-MM-DD, got '1994-1-1'}}
%a = meld.literal #meld.date<"1994-1-1">

// -----

// expected-error @+1 {{expected a date of the form YYYY-MM-DD, got '1994-13-01'}}
%a = meld.literal #meld.date<"1994-13-01">

// -----

// A day the month does not have, which the calendar would otherwise roll
// into the next one.
// expected-error @+1 {{expected a date of the form YYYY-MM-DD, got '1994-02-30'}}
%a = meld.literal #meld.date<"1994-02-30">

// -----

// 1900 is the hundred-year exception to the leap year, so it has no 29th of
// February; 2000 is the four-hundred-year exception to that, and does.
// expected-error @+1 {{expected a date of the form YYYY-MM-DD, got '1900-02-29'}}
%a = meld.literal #meld.date<"1900-02-29">

// -----

// A day past the last one a date holds,
// expected-error @+1 {{expected a date of the form YYYY-MM-DD, got '5881580-07-12'}}
%a = meld.literal #meld.date<"5881580-07-12">

// -----

// And one before the first.
// expected-error @+1 {{expected a date of the form YYYY-MM-DD, got '-5877641-06-22'}}
%a = meld.literal #meld.date<"-5877641-06-22">

// -----

// A year of more than four digits is written with no zeros before it, so
// that each date has one spelling.
// expected-error @+1 {{expected a date of the form YYYY-MM-DD, got '01994-01-01'}}
%a = meld.literal #meld.date<"01994-01-01">

// -----

// expected-error @+1 {{expected a date of the form YYYY-MM-DD, got '994-01-01'}}
%a = meld.literal #meld.date<"994-01-01">

// -----

// A decimal is rounded to fit no type: one with more digits than its
// precision is no value of it.
// expected-error @+1 {{'123.45' has more digits than !meld.decimal<4, 2> holds}}
%a = meld.literal #meld.decimal<4, "123.45">

// -----

// expected-error @+1 {{expected a scale of at most the precision 2, got 3}}
%a = meld.literal #meld.decimal<2, "0.125">

// -----

// expected-error @+1 {{expected a decimal number such as "-12.34", got '1e5'}}
%a = meld.literal #meld.decimal<9, "1e5">

// -----

// expected-error @+1 {{expected a decimal number such as "-12.34", got '1.'}}
%a = meld.literal #meld.decimal<9, "1.">

// -----

// NULL inhabits only a nullable type.
// expected-error @+1 {{result #0 must be a scalar type extended with NULL, but got 'f64'}}
%a = meld.null : f64

// -----

// expected-error @+1 {{result #0 must be a scalar type extended with NULL, but got '!meld.relation<i32>'}}
%a = meld.null : !meld.relation<i32>
