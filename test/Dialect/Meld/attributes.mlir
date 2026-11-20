// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The operations that take these attributes come later, so they are exercised
// where an attribute can stand alone: on the module.

// RUN: meld-opt %s | meld-opt | FileCheck %s

// CHECK-LABEL: cast_failure
module @cast_failure attributes {meld.probe = [
  // CHECK-SAME: #meld.cast_failure<error>, #meld.cast_failure<return_null>
  #meld.cast_failure<error>, #meld.cast_failure<return_null>
]} {}

// SQL's ASC and DESC and its NULLS FIRST and NULLS LAST, in the four
// combinations Substrait writes as one value each.
// CHECK-LABEL: sort_direction
module @sort_direction attributes {meld.probe = [
  // CHECK-SAME: #meld.sort_direction<asc_nulls_first>,
  // CHECK-SAME: #meld.sort_direction<asc_nulls_last>,
  // CHECK-SAME: #meld.sort_direction<desc_nulls_first>,
  // CHECK-SAME: #meld.sort_direction<desc_nulls_last>
  #meld.sort_direction<asc_nulls_first>,
  #meld.sort_direction<asc_nulls_last>,
  #meld.sort_direction<desc_nulls_first>,
  #meld.sort_direction<desc_nulls_last>
]} {}
