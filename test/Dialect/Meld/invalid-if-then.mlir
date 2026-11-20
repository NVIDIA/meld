// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// expected-error @+1 {{'meld.if_then' op expected the condition of clause 0 to be of type i1 or !meld.nullable<i1>, got 'i64'}}
%r = meld.if_then {
  %c = meld.literal 3 : i64
  meld.yield %c : i64
} then {
  %v = meld.literal 1 : i64
  meld.yield %v : i64
} else {
  %z = meld.literal 0 : i64
  meld.yield %z : i64
}

// -----

// A later clause is checked like the first.
// expected-error @+1 {{'meld.if_then' op expected the condition of clause 1 to be of type i1 or !meld.nullable<i1>, got 'f64'}}
%r = meld.if_then {
  %c = meld.literal true
  meld.yield %c : i1
} then {
  %v = meld.literal 1 : i64
  meld.yield %v : i64
} else if {
  %d = meld.literal 1.000000e+00 : f64
  meld.yield %d : f64
} then {
  %w = meld.literal 2 : i64
  meld.yield %w : i64
} else {
  %z = meld.literal 0 : i64
  meld.yield %z : i64
}

// -----

// Every arm yields the type of the operation exactly; the importer inserts
// the casts that reconcile arms Substrait left disagreeing.
// expected-error @+1 {{'meld.if_then' op expected clause 0 to yield 'i64', the type of the operation, got 'i32'}}
%r = meld.if_then {
  %c = meld.literal true
  meld.yield %c : i1
} then {
  %v = meld.literal 1 : i32
  meld.yield %v : i32
} else {
  %z = meld.literal 0 : i64
  meld.yield %z : i64
}

// -----

// Nullability is part of the type, so an arm that may be NULL and an else
// that may not do not agree.
// expected-error @+1 {{'meld.if_then' op expected clause 0 to yield 'i64', the type of the operation, got '!meld.nullable<i64>'}}
%r = meld.if_then {
  %c = meld.literal true
  meld.yield %c : i1
} then {
  %v = meld.null : !meld.nullable<i64>
  meld.yield %v : !meld.nullable<i64>
} else {
  %z = meld.literal 0 : i64
  meld.yield %z : i64
}

// -----

%r = meld.if_then {
  %c = meld.literal true
  // expected-error @+1 {{'meld.yield' op expected a clause to yield exactly one condition, got 2 values}}
  meld.yield %c, %c : i1, i1
} then {
  %v = meld.literal 1 : i64
  meld.yield %v : i64
} else {
  %z = meld.literal 0 : i64
  meld.yield %z : i64
}

// -----

%r = meld.if_then {
  %c = meld.literal true
  meld.yield %c : i1
} then {
  %v = meld.literal 1 : i64
  // expected-error @+1 {{'meld.yield' op expected a clause to yield exactly one value, got 2 values}}
  meld.yield %v, %v : i64, i64
} else {
  %z = meld.literal 0 : i64
  meld.yield %z : i64
}

// -----

// The else arm names the operation's type, so one that yields nothing is
// caught while parsing, before there is an operation to complain about.
%r = meld.if_then {
  %c = meld.literal true
  meld.yield %c : i1
} then {
  %v = meld.literal 1 : i64
  meld.yield %v : i64
// expected-error @+1 {{expected the else arm to yield one value}}
} else {
  meld.yield
}

// -----

// The else arm is not optional, unlike Substrait's, so the parser goes
// looking for it and finds whatever comes next instead.
%r = meld.if_then {
  %c = meld.literal true
  meld.yield %c : i1
} then {
  %v = meld.literal 1 : i64
  meld.yield %v : i64
}
// expected-error @+1 {{expected 'else'}}
%s = meld.literal 0 : i64

// -----

// The arms refer to the fields of the enclosing region, so they take no
// arguments of their own.
// expected-error @+1 {{'meld.if_then' op region #0 should have no arguments}}
%r = meld.if_then {
^bb0(%x: i64):
  %c = meld.literal true
  meld.yield %c : i1
} then {
  %v = meld.literal 1 : i64
  meld.yield %v : i64
} else {
  %z = meld.literal 0 : i64
  meld.yield %z : i64
}

// -----

// expected-error @+1 {{'meld.if_then' op result #0 must be a Meld scalar type, optionally nullable, but got '!meld.relation<i64>'}}
%r = meld.if_then {
  %c = meld.literal true
  meld.yield %c : i1
} then {
  %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i64>
  meld.yield %t : !meld.relation<i64>
} else {
  %u = meld.named_table ["u"] columns ["x"] : !meld.relation<i64>
  meld.yield %u : !meld.relation<i64>
}
