// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// CHECK-LABEL: meld.plan version "0.99.0"
meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "extension:io.substrait:functions_comparison"
  meld.extension_urn @arithmetic
      "extension:io.substrait:functions_arithmetic"
  meld.function @gt in @comparison "gt:fp64_fp64"
  meld.function @is_zero in @comparison "equal:fp64_fp64"
  meld.function @divide in @arithmetic "divide:fp64_fp64"

  meld.root names ["bucket", "ratio"] {
    %t = meld.named_table ["readings"] columns ["reading", "scale"]
        : !meld.relation<f64, f64>

    %classified = meld.project %t {
    ^bb0(%reading: f64, %scale: f64):
      // Several clauses, tried in order.
      // CHECK: %[[BUCKET:.*]] = meld.if_then {
      %bucket = meld.if_then {
        %high = meld.literal 3.000000e+01 : f64
        // CHECK: meld.yield %{{.*}} : i1
        %hot = meld.call @gt(%reading, %high) : (f64, f64) -> i1
        meld.yield %hot : i1
      // CHECK: } then {
      } then {
        %two = meld.literal 2 : i64
        meld.yield %two : i64
      // CHECK: } else if {
      } else if {
        %low = meld.literal 1.000000e+01 : f64
        %warm = meld.call @gt(%reading, %low) : (f64, f64) -> i1
        meld.yield %warm : i1
      // CHECK: } then {
      } then {
        %one = meld.literal 1 : i64
        meld.yield %one : i64
      // CHECK: } else {
      } else {
        %zero = meld.literal 0 : i64
        meld.yield %zero : i64
      }

      // The arms are regions so that the division is not evaluated when the
      // condition that rules it out holds.
      // CHECK: %[[RATIO:.*]] = meld.if_then {
      %ratio = meld.if_then {
        %nought = meld.literal 0.000000e+00 : f64
        %zero_scale = meld.call @is_zero(%scale, %nought) : (f64, f64) -> i1
        meld.yield %zero_scale : i1
      } then {
        %missing = meld.null : !meld.nullable<f64>
        meld.yield %missing : !meld.nullable<f64>
      } else {
        %quotient = meld.call @divide(%reading, %scale)
            : (f64, f64) -> !meld.nullable<f64>
        meld.yield %quotient : !meld.nullable<f64>
      }

      // CHECK: meld.yield %[[BUCKET]], %[[RATIO]]
      meld.yield %bucket, %ratio : i64, !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<f64>>

    meld.yield %classified : !meld.relation<i64, !meld.nullable<f64>>
  }
}

// One clause and an else is the smallest the operation gets, and a condition
// may be NULL, which does not hold.
// CHECK-LABEL: meld.plan version "1.0.0"
meld.plan version "1.0.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"]
        : !meld.relation<!meld.nullable<i1>>
    %p = meld.project %t {
    ^bb0(%flag: !meld.nullable<i1>):
      // CHECK: meld.if_then {
      // CHECK-NEXT: meld.yield %{{.*}} : !meld.nullable<i1>
      %picked = meld.if_then {
        meld.yield %flag : !meld.nullable<i1>
      } then {
        %one = meld.literal 1 : i64
        meld.yield %one : i64
      } else {
        %zero = meld.literal 0 : i64
        meld.yield %zero : i64
      }
      meld.yield %picked : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}

// An arm may hold another conditional.
// CHECK-LABEL: meld.plan version "2.0.0"
meld.plan version "2.0.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["a", "b"] : !meld.relation<i1, i1>
    %p = meld.project %t {
    ^bb0(%a: i1, %b: i1):
      // CHECK: meld.if_then {
      %nested = meld.if_then {
        meld.yield %a : i1
      } then {
        // CHECK: meld.if_then {
        %inner = meld.if_then {
          meld.yield %b : i1
        } then {
          %three = meld.literal 3 : i64
          meld.yield %three : i64
        } else {
          %two = meld.literal 2 : i64
          meld.yield %two : i64
        }
        meld.yield %inner : i64
      } else {
        %one = meld.literal 1 : i64
        meld.yield %one : i64
      }
      meld.yield %nested : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}
