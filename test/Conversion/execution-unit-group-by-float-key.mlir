// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// The table compares a key by its bits, so two keys that are to count as
// one value have to reach it spelled the same way. Floating-point equality
// disagrees with grouping twice over: a NaN is not even itself, and -0.0
// and 0.0 are one value though their bits differ. The unit settles both
// before handing the key over, which is work only it can do — by the time
// the key is a word, what it means is gone.

// CHECK-LABEL: func.func @meld_unit_0(

// The zero a key is made signless by and the NaN every NaN is made to
// stand for are constants, and a constant is made once at the top of the
// unit and used from wherever it is wanted.
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f64
// CHECK-DAG: %[[QUIET:.*]] = arith.constant 0x7FF8000000000000 : f64

// CHECK: %[[KEY:.*]] = func.call @meld_load_payload_f64(
// CHECK: %[[IS_NAN:.*]] = arith.cmpf uno, %[[KEY]], %[[KEY]] : f64
// CHECK: %[[SIGNLESS:.*]] = arith.addf %[[KEY]], %[[ZERO]] : f64
// CHECK: %[[CANONICAL:.*]] = arith.select %[[IS_NAN]], %[[QUIET]], %[[SIGNLESS]]

// The key leaves as the bits it is written in, which the packing does and
// the unit no longer says anything about beyond handing the key over.
// CHECK: func.call @meld_pack_words_f64(%{{.*}}, %[[CANONICAL]])
// CHECK: llvm.call @meld_group_slot(

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["key", "rows"] {
    %t = meld.named_table ["t"] columns ["k"] : !meld.relation<f64>

    %grouped = meld.aggregate %t keys {
    ^bb0(%k: f64):
      meld.yield %k : f64
    } measures {
    ^bb0(%k: f64):
      %rows = meld.measure all @count(%k) : (f64) -> i64
      meld.yield %rows : i64
    } : !meld.relation<f64, i64>

    meld.yield %grouped : !meld.relation<f64, i64>
  }
}
