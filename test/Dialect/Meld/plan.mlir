// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// The declarations of TPC-H Q6, as the plan corpus states them: the URNs and
// function keys are kept exactly, and never resolved.

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  // CHECK-NEXT: meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
  meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
  // CHECK-NEXT: meld.extension_urn @boolean "extension:io.substrait:functions_boolean"
  meld.extension_urn @boolean "extension:io.substrait:functions_boolean"
  // CHECK-NEXT: meld.extension_urn @arithmetic "extension:io.substrait:functions_arithmetic"
  meld.extension_urn @arithmetic "extension:io.substrait:functions_arithmetic"

  // CHECK-NEXT: meld.function @gte_date in @comparison "gte:date_date"
  meld.function @gte_date in @comparison "gte:date_date"
  // CHECK-NEXT: meld.function @lt_date in @comparison "lt:date_date"
  meld.function @lt_date in @comparison "lt:date_date"
  // CHECK-NEXT: meld.function @between in @comparison "between:fp64_fp64_fp64"
  meld.function @between in @comparison "between:fp64_fp64_fp64"
  // CHECK-NEXT: meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @lt in @comparison "lt:fp64_fp64"
  // CHECK-NEXT: meld.function @and in @boolean "and:bool"
  meld.function @and in @boolean "and:bool"
  // CHECK-NEXT: meld.function @multiply in @arithmetic "multiply:fp64_fp64"
  meld.function @multiply in @arithmetic "multiply:fp64_fp64"
}

// A URN Meld assigns, for a namespace Substrait has no extension file for.
// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  // CHECK-NEXT: meld.extension_urn @cudf_ast "urn:meld:cudf:ast"
  meld.extension_urn @cudf_ast "urn:meld:cudf:ast"
  // CHECK-NEXT: meld.extension_urn @cudf_row_ir "urn:meld:cudf:row_ir"
  meld.extension_urn @cudf_row_ir "urn:meld:cudf:row_ir"
  // A cuDF operator has no Substrait signature, so the key is just the name.
  // CHECK-NEXT: meld.function @pymod in @cudf_ast "PYMOD"
  meld.function @pymod in @cudf_ast "PYMOD"
  // CHECK-NEXT: meld.function @mul_overflow in @cudf_row_ir "MUL_OVERFLOW"
  meld.function @mul_overflow in @cudf_row_ir "MUL_OVERFLOW"
}

// An empty plan is a plan.
// CHECK-LABEL: meld.plan version "1.2.3"
// CHECK-NEXT: }
meld.plan version "1.2.3" {
}
