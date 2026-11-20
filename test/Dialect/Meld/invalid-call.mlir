// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// The callee has to be a function declared by the plan. Nothing in the
// dialect invents one.
meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{'meld.call' op 'add' does not name a meld.function}}
      %r = meld.call @add(%x, %x) : (i32, i32) -> i32
      meld.yield %r : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}

// -----

// A URN is a namespace, not something to call.
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "extension:io.substrait:functions_arithmetic"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{'meld.call' op 'arithmetic' does not name a meld.function}}
      %r = meld.call @arithmetic(%x) : (i32) -> i32
      meld.yield %r : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}

// -----

// An option is a name and the preferences for it, in the order they should be
// tried, so a bare string is not one.
meld.plan version "0.99.0" {
  meld.extension_urn @row_ir "urn:meld:cudf:row_ir"
  meld.function @mul in @row_ir "MUL_OVERFLOW"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{'meld.call' op expected option 'error_policy' to be an array of preferences, got "NULLIFY"}}
      %r = meld.call @mul(%x) options {error_policy = "NULLIFY"} : (i32) -> i32
      meld.yield %r : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}

// -----

// An option with no preference says nothing.
meld.plan version "0.99.0" {
  meld.extension_urn @row_ir "urn:meld:cudf:row_ir"
  meld.function @mul in @row_ir "MUL_OVERFLOW"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{'meld.call' op expected option 'error_policy' to state at least one preference}}
      %r = meld.call @mul(%x) options {error_policy = []} : (i32) -> i32
      meld.yield %r : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}

// -----

// Preferences are strings, even the ones that spell a number.
meld.plan version "0.99.0" {
  meld.extension_urn @row_ir "urn:meld:cudf:row_ir"
  meld.function @cast in @row_ir "CAST"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{'meld.call' op expected preference 0 of option 'target_scale' to be a non-empty string, got -2 : i64}}
      %r = meld.call @cast(%x) options {target_scale = [-2]} : (i32) -> i32
      meld.yield %r : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.extension_urn @row_ir "urn:meld:cudf:row_ir"
  meld.function @mul in @row_ir "MUL_OVERFLOW"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{'meld.call' op expected preference 1 of option 'error_policy' to be a non-empty string, got ""}}
      %r = meld.call @mul(%x) options {error_policy = ["NULLIFY", ""]}
          : (i32) -> i32
      meld.yield %r : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}

// -----

// A call takes fields, not relations.
meld.plan version "0.99.0" {
  meld.extension_urn @row_ir "urn:meld:cudf:row_ir"
  meld.function @count in @row_ir "COUNT"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{'meld.call' op operand #0 must be variadic of a Meld scalar type, optionally nullable, or a string constant, but got '!meld.relation<i32>'}}
      %r = meld.call @count(%t) : (!meld.relation<i32>) -> i32
      meld.yield %r : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}

// -----

// And produces one.
meld.plan version "0.99.0" {
  meld.extension_urn @row_ir "urn:meld:cudf:row_ir"
  meld.function @f in @row_ir "F"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %p = meld.project %t {
    ^bb0(%x: i32):
      // expected-error @+1 {{'meld.call' op result #0 must be a Meld scalar type, optionally nullable, but got '!meld.relation<i32>'}}
      %r = meld.call @f(%x) : (i32) -> !meld.relation<i32>
      meld.yield %x : i32
    } : !meld.relation<i32>
    meld.yield %p : !meld.relation<i32>
  }
}

// -----

// An enum argument is a keyword; a string literal is not one.
meld.plan version "0.99.0" {
  meld.extension_urn @datetime "extension:io.substrait:functions_datetime"
  meld.function @extract in @datetime "extract:req_date"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["d"] : !meld.relation<!meld.date>
    %p = meld.project %t {
    ^bb0(%d: !meld.date):
      // expected-error @+1 {{expected a value, or a keyword as an enum argument}}
      %r = meld.call @extract("YEAR", %d) : (!meld.date) -> i64
      meld.yield %r : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}

// -----

// Where an enum stands is one of the call's arguments.
meld.plan version "0.99.0" {
  meld.extension_urn @datetime "extension:io.substrait:functions_datetime"
  meld.function @extract in @datetime "extract:req_date"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["d"] : !meld.relation<!meld.date>
    %p = meld.project %t {
    ^bb0(%d: !meld.date):
      // expected-error @+1 {{'meld.call' op expected enum argument positions in order and among the 2 arguments, got array<i32: 2>}}
      %r = "meld.call"(%d) <{callee = @extract, enumPositions = array<i32: 2>,
                             enumValues = ["YEAR"]}> : (!meld.date) -> i64
      meld.yield %r : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}

// -----

meld.plan version "0.99.0" {
  meld.extension_urn @datetime "extension:io.substrait:functions_datetime"
  meld.function @extract in @datetime "extract:req_date"
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["d"] : !meld.relation<!meld.date>
    %p = meld.project %t {
    ^bb0(%d: !meld.date):
      // expected-error @+1 {{'meld.call' op expected a value for each enum argument's position}}
      %r = "meld.call"(%d) <{callee = @extract, enumPositions = array<i32: 0>}>
          : (!meld.date) -> i64
      meld.yield %r : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}
