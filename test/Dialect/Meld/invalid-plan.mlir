// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// expected-error @+1 {{expected a version of the form "major.minor" or "major.minor.patch", got "banana"}}
meld.plan version "banana" {}

// -----

// expected-error @+1 {{expected a version of the form "major.minor" or "major.minor.patch", got "0"}}
meld.plan version "0" {}

// -----

// expected-error @+1 {{expected a version of the form "major.minor" or "major.minor.patch", got "0.99.0.1"}}
meld.plan version "0.99.0.1" {}

// -----

// expected-error @+1 {{expected each version component to be a number, got "0.x"}}
meld.plan version "0.x" {}

// -----

// expected-error @+1 {{expected each version component to be a number, got "0..1"}}
meld.plan version "0..1" {}

// -----

// A plan holds declarations and roots, not arbitrary operations.
meld.plan version "0.99.0" {
  // expected-error @+1 {{'meld.plan' op is not a declaration or a root, so it cannot appear directly in a meld.plan}}
  meld.plan version "0.99.0" {}
}

// -----

// A relation has to be inside a root to be part of the plan's output.
meld.plan version "0.99.0" {
  // expected-error @+1 {{'meld.named_table' op is not a declaration or a root, so it cannot appear directly in a meld.plan}}
  %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
}

// -----

// A function's namespace has to be one the plan declares. Substrait would
// leave a dangling anchor here; the symbol table catches it.
meld.plan version "0.99.0" {
  // expected-error @+1 {{'nowhere' does not name a meld.extension_urn}}
  meld.function @lt in @nowhere "lt:fp64_fp64"
}

// -----

// The reference has to be to a URN, not to another function.
meld.plan version "0.99.0" {
  meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
  meld.function @lt in @comparison "lt:fp64_fp64"
  // expected-error @+1 {{'lt' does not name a meld.extension_urn}}
  meld.function @gt in @lt "gt:fp64_fp64"
}

// -----

meld.plan version "0.99.0" {
  // expected-error @+1 {{expected a non-empty URN}}
  meld.extension_urn @comparison ""
}

// -----

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
  // expected-error @+1 {{expected a non-empty function name}}
  meld.function @lt in @comparison ""
}

// -----

// Symbols are unique within a plan, which is what replaces Substrait's
// requirement that anchors be distinct.
meld.plan version "0.99.0" {
  // expected-note @+1 {{see existing symbol definition here}}
  meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
  // expected-error @+1 {{redefinition of symbol named 'comparison'}}
  meld.extension_urn @comparison "extension:io.substrait:functions_boolean"
}
