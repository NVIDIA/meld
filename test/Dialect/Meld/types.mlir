// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The dialect has no operations yet, so the types are exercised where a type
// can still stand alone: as an attribute on the module.

// RUN: meld-opt %s | meld-opt | FileCheck %s

// CHECK-LABEL: temporal
module @temporal attributes {meld.probe = [
  // CHECK-SAME: !meld.date
  !meld.date,
  // CHECK-SAME: !meld.timestamp<s>, !meld.timestamp<ms>,
  // CHECK-SAME: !meld.timestamp<us>, !meld.timestamp<ns>
  !meld.timestamp<s>, !meld.timestamp<ms>, !meld.timestamp<us>,
  !meld.timestamp<ns>
]} {}

// CHECK-LABEL: decimals
module @decimals attributes {meld.probe = [
  // CHECK-SAME: !meld.decimal<15, 2>, !meld.decimal<1, 0>, !meld.decimal<38, 38>
  !meld.decimal<15, 2>, !meld.decimal<1, 0>, !meld.decimal<38, 38>,
  // CHECK-SAME: !meld.nullable<!meld.decimal<18, 4>>
  !meld.nullable<!meld.decimal<18, 4>>
]} {}

// CHECK-LABEL: strings
module @strings attributes {meld.probe = [
  // CHECK-SAME: !meld.varchar, !meld.nullable<!meld.varchar>
  !meld.varchar, !meld.nullable<!meld.varchar>,
  // CHECK-SAME: !meld.relation<!meld.varchar, i64>
  !meld.relation<!meld.varchar, i64>
]} {}

// CHECK-LABEL: dictionaries
module @dictionaries attributes {meld.probe = [
  // CHECK-SAME: !meld.dict_string<"country">, !meld.dict_string<"product">
  !meld.dict_string<"country">, !meld.dict_string<"product">,
  // A domain is a name and nothing else, so anything may be one.
  // CHECK-SAME: !meld.dict_string<"tpch.lineitem.l_returnflag">
  !meld.dict_string<"tpch.lineitem.l_returnflag">,
  // A string names no domain, because which one it is a string of is
  // decided by what it is compared against.
  // CHECK-SAME: !meld.string
  !meld.string
]} {}

// CHECK-LABEL: nullable
module @nullable attributes {meld.probe = [
  // CHECK-SAME: !meld.nullable<i1>, !meld.nullable<i8>, !meld.nullable<i16>,
  // CHECK-SAME: !meld.nullable<i32>, !meld.nullable<i64>
  !meld.nullable<i1>, !meld.nullable<i8>, !meld.nullable<i16>,
  !meld.nullable<i32>, !meld.nullable<i64>,
  // CHECK-SAME: !meld.nullable<f32>, !meld.nullable<f64>
  !meld.nullable<f32>, !meld.nullable<f64>,
  // CHECK-SAME: !meld.nullable<!meld.date>, !meld.nullable<!meld.timestamp<us>>
  !meld.nullable<!meld.date>, !meld.nullable<!meld.timestamp<us>>,
  // CHECK-SAME: !meld.nullable<!meld.dict_string<"country">>
  !meld.nullable<!meld.dict_string<"country">>
]} {}

// CHECK-LABEL: relations
module @relations attributes {meld.probe = [
  // A relation with no fields.
  // CHECK-SAME: !meld.relation<>
  !meld.relation<>,
  // CHECK-SAME: !meld.relation<!meld.nullable<f64>>
  !meld.relation<!meld.nullable<f64>>,
  // CHECK-SAME: !meld.relation<!meld.nullable<f64>, f64, !meld.date>
  !meld.relation<!meld.nullable<f64>, f64, !meld.date>,
  // CHECK-SAME: !meld.relation<!meld.dict_string<"country">, i64>
  !meld.relation<!meld.dict_string<"country">, i64>
]} {}
