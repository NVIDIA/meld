// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

%a = meld.literal 3 : i64
// A cast to the type the value already has says nothing.
// expected-error @+1 {{'meld.cast' op casts 'i64' to itself}}
%b = meld.cast %a : i64 to i64 failure error

// -----

%a = meld.null : !meld.nullable<i64>
// expected-error @+1 {{'meld.cast' op casts '!meld.nullable<i64>' to itself}}
%b = meld.cast %a : !meld.nullable<i64> to !meld.nullable<i64> failure error

// -----

%a = meld.null : !meld.nullable<i64>
// A NULL input yields NULL, which is not a failure and has nowhere to go if
// the result cannot hold one.
// expected-error @+1 {{'meld.cast' op casts from '!meld.nullable<i64>', which may be NULL, to 'f64', which may not}}
%b = meld.cast %a : !meld.nullable<i64> to f64 failure error

// -----

%a = meld.literal 3 : i64
// expected-error @+1 {{'meld.cast' op returns NULL on failure, but 'f64' has no NULL to return}}
%b = meld.cast %a : i64 to f64 failure return_null

// -----

%a = meld.literal 3 : i64
// expected-error @+1 {{'meld.cast' op result #0 must be a Meld scalar type, optionally nullable, but got '!meld.relation<i64>'}}
%b = meld.cast %a : i64 to !meld.relation<i64> failure error

// -----

%a = meld.null : !meld.nullable<!meld.dict_string<"country">>
// A dictionary-encoded string is a string, so its code is not a number to
// be had: it is the position a dictionary gave a value, which says nothing
// about the value.
// expected-error @+1 {{'meld.cast' op casts '!meld.nullable<!meld.dict_string<"country">>' to '!meld.nullable<i32>' is invalid}}
%b = meld.cast %a : !meld.nullable<!meld.dict_string<"country">> to !meld.nullable<i32> failure error

// -----

%a = meld.literal 3 : i32
// Nor the other way: only a dictionary hands out codes, and nothing says
// this integer is one it ever handed out.
// expected-error @+1 {{'meld.cast' op casts 'i32' to '!meld.dict_string<"country">' is invalid}}
%b = meld.cast %a : i32 to !meld.dict_string<"country"> failure error

// -----

%a = meld.null : !meld.nullable<!meld.dict_string<"country">>
// Two domains number their strings separately, so a code of one is not a
// code of the other and there is nothing to convert between them.
// expected-error @+1 {{'meld.cast' op casts '!meld.nullable<!meld.dict_string<"country">>' to '!meld.nullable<!meld.dict_string<"product">>' is invalid}}
%b = meld.cast %a : !meld.nullable<!meld.dict_string<"country">>
    to !meld.nullable<!meld.dict_string<"product">> failure error

// -----

%a = meld.literal 3 : i64
// Substrait's own name for the behaviour that raises an error is not a
// spelling the dialect takes.
// expected-error @+1 {{expected 'error' or 'return_null', got 'throw_exception'}}
%b = meld.cast %a : i64 to f64 failure throw_exception

// -----

%a = meld.literal 3 : i64
// The behaviour is not optional, so the parser goes looking for it and finds
// whatever comes next instead.
%b = meld.cast %a : i64 to f64
// expected-error @+1 {{expected 'failure'}}
%c = meld.literal 0 : i64
