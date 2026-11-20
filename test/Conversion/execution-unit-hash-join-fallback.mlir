// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// Three joins that read like equi joins and are not pairings a table can
// narrow. Each falls back to pairing every row with every other.
// CHECK-NOT: meld_join_rows
// CHECK-NOT: @meld_join_rows

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.extension_urn @boolean "urn:boolean"
  meld.function @equal in @comparison "equal:i64_i64"
  meld.function @equal_fp in @comparison "equal:fp64_fp64"
  meld.function @add in @arithmetic "add:i64_i64"
  meld.function @or in @boolean "or:bool"

  // Floating point keys.
  meld.root names ["x"] {
    %left = meld.named_table ["left"] columns ["x"] : !meld.relation<f64>
    %right = meld.named_table ["right"] columns ["y"] : !meld.relation<f64>
    %paired = meld.cross_join %left, %right : !meld.relation<f64>, !meld.relation<f64>
    %matched = meld.filter %paired {
    ^bb0(%x: f64, %y: f64):
      %same = meld.call @equal_fp(%x, %y) : (f64, f64) -> i1
      meld.yield %same : i1
    }
    %answer = meld.project %matched {
    ^bb0(%x: f64, %y: f64):
      meld.yield %x : f64
    } : !meld.relation<f64>
    meld.yield %answer : !meld.relation<f64>
  }

  // A build side worked out rather than read. A row id names a row of a
  // table; the rows of a projection are never anywhere to go back to.
  meld.root names ["x"] {
    %left = meld.named_table ["left"] columns ["x"] : !meld.relation<i64>
    %right = meld.named_table ["right"] columns ["y"] : !meld.relation<i64>
    %shifted = meld.project %right {
    ^bb0(%y: i64):
      %one = meld.literal 1 : i64
      %next = meld.call @add(%y, %one) : (i64, i64) -> i64
      meld.yield %next : i64
    } : !meld.relation<i64>
    %paired = meld.cross_join %left, %shifted : !meld.relation<i64>, !meld.relation<i64>
    %matched = meld.filter %paired {
    ^bb0(%x: i64, %y: i64):
      %same = meld.call @equal(%x, %y) : (i64, i64) -> i1
      meld.yield %same : i1
    }
    %answer = meld.project %matched {
    ^bb0(%x: i64, %y: i64):
      meld.yield %x : i64
    } : !meld.relation<i64>
    meld.yield %answer : !meld.relation<i64>
  }

  // An equality under an `or`. Neither arm has to hold for the pair to be
  // kept, so narrowing to the rows one arm agrees with would throw away
  // pairs the other would have kept.
  meld.root names ["x"] {
    %left = meld.named_table ["left"] columns ["x", "w"] : !meld.relation<i64, i64>
    %right = meld.named_table ["right"] columns ["y"] : !meld.relation<i64>
    %paired = meld.cross_join %left, %right
        : !meld.relation<i64, i64>, !meld.relation<i64>
    %matched = meld.filter %paired {
    ^bb0(%x: i64, %w: i64, %y: i64):
      %onKey = meld.call @equal(%x, %y) : (i64, i64) -> i1
      %onOther = meld.call @equal(%w, %y) : (i64, i64) -> i1
      %either = meld.call @or(%onKey, %onOther) : (i1, i1) -> i1
      meld.yield %either : i1
    }
    %answer = meld.project %matched {
    ^bb0(%x: i64, %w: i64, %y: i64):
      meld.yield %x : i64
    } : !meld.relation<i64>
    meld.yield %answer : !meld.relation<i64>
  }
}

// Each is the nested-loop pairing instead: the probe side's fragments and
// rows, and then the build side's, all the way down.
// CHECK-LABEL: func.func @meld_unit_0
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: arith.cmpf

// CHECK-LABEL: func.func @meld_unit_1
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: arith.cmpi eq

// CHECK-LABEL: func.func @meld_unit_2
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: arith.ori
