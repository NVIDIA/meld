// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// Nullability is part of the type, so it cannot be applied twice.
// expected-error @+1 {{expected a scalar type to make nullable, got '!meld.nullable<f64>'}}
module attributes {meld.probe = !meld.nullable<!meld.nullable<f64>>} {}

// -----

// A relation is not a scalar, and its fields carry their own nullability.
// expected-error @+1 {{expected a scalar type to make nullable, got '!meld.relation<i32>'}}
module attributes {meld.probe = !meld.nullable<!meld.relation<i32>>} {}

// -----

// Integer widths Substrait has no spelling for mean nothing to a backend.
// expected-error @+1 {{expected a scalar type to make nullable, got 'i7'}}
module attributes {meld.probe = !meld.nullable<i7>} {}

// -----

// Substrait's integers are signless; a sign carried by the type would be a
// second place for it to live, beside the function signature.
// expected-error @+1 {{expected a scalar type to make nullable, got 'si32'}}
module attributes {meld.probe = !meld.nullable<si32>} {}

// -----

// expected-error @+1 {{expected a scalar type to make nullable, got 'f16'}}
module attributes {meld.probe = !meld.nullable<f16>} {}

// -----

// A relation is not a field: nesting one would make a field reference
// ambiguous.
// expected-error @+1 {{field 0 must be a scalar type, optionally nullable, got '!meld.relation<i32>'}}
module attributes {meld.probe = !meld.relation<!meld.relation<i32>>} {}

// -----

// expected-error @+1 {{field 1 must be a scalar type, optionally nullable, got '!meld.relation<>'}}
module attributes {meld.probe = !meld.relation<i32, !meld.relation<>>} {}

// -----

// Nor is a string constant: what a column holds is codes, and a string is
// of no domain until something compares it against some.
// expected-error @+1 {{field 0 must be a scalar type, optionally nullable, got '!meld.string'}}
module attributes {meld.probe = !meld.relation<!meld.string>} {}

// -----

// A string is not made nullable either: NULL is a value a column has, and
// a constant is not one.
// expected-error @+1 {{expected a scalar type to make nullable, got '!meld.string'}}
module attributes {meld.probe = !meld.nullable<!meld.string>} {}

// -----

// expected-error @+2 {{expected ::mlir::meld::TimeUnit to be one of: s, ms, us, ns}}
// expected-error @+1 {{failed to parse Meld_TimestampType parameter 'unit'}}
module attributes {meld.probe = !meld.timestamp<ps>} {}

// -----

// A decimal of no digits holds nothing, and one of more than 38 is held in no
// integer a backend has.
// expected-error @+1 {{expected a precision from 1 to 38, got 0}}
module attributes {meld.probe = !meld.decimal<0, 0>} {}

// -----

// expected-error @+1 {{expected a precision from 1 to 38, got 39}}
module attributes {meld.probe = !meld.decimal<39, 2>} {}

// -----

// expected-error @+1 {{expected a scale of at most the precision 4, got 5}}
module attributes {meld.probe = !meld.decimal<4, 5>} {}

// -----

// A domain with no name names no dictionary.
// expected-error @+1 {{expected the name of a dictionary domain, got an empty one}}
module attributes {meld.probe = !meld.dict_string<"">} {}

// -----

// The domain is a string and not a bare word, so that a dictionary may be
// named whatever an import calls it.
// expected-error @+2 {{expected string}}
// expected-error @+1 {{failed to parse Meld_DictStringType parameter 'domain'}}
module attributes {meld.probe = !meld.dict_string<country>} {}
