// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// Literals are loaded out of a buffer, at the top of the unit and above
// both loops, wherever they stand in the plan: the roots below have one
// under a filter and one inside a projection. The two differ only in their
// values, so they lower to the same code over the same offsets.

// A value sits at a multiple of its own width, so the price starts at 8 and
// the four bytes behind the date are padding. The fee follows at 16, slots
// going in the order the plan is walked.
// CHECK: module attributes {meld.literals = [
// CHECK-SAME: [8766 : i32, 2.400000e+01, 1.500000e+00],
// CHECK-SAME: [9131 : i32, 2.500000e+01, 2.500000e+00]
// CHECK-SAME: ]}

// CHECK-LABEL: func.func @meld_unit_0
// CHECK-SAME: (%{{[^:]*}}: i64, %{{[^:]*}}: i64, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %[[LITERALS:[^:]*]]: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %{{[^:]*}}: !llvm.ptr,
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr)

// Nothing writes to the buffer while a unit runs, hence `invariant`.
// CHECK-DAG: %[[AT_FEE:.*]] = llvm.getelementptr inbounds %[[LITERALS]][16]
// CHECK-DAG: %[[FEE:.*]] = llvm.load %[[AT_FEE]] invariant {{.*}} -> f64
// CHECK-DAG: %[[AT_PRICE:.*]] = llvm.getelementptr inbounds %[[LITERALS]][8]
// CHECK-DAG: %[[PRICE:.*]] = llvm.load %[[AT_PRICE]] invariant {{.*}} -> f64
// CHECK-DAG: %[[AT_DATE:.*]] = llvm.getelementptr inbounds %[[LITERALS]][0]
// CHECK-DAG: %[[DATE:.*]] = llvm.load %[[AT_DATE]] invariant {{.*}} -> i32

// All three are above the loop over fragments and the loop over rows, the
// projection's no less than the filter's, so no row pays for any of them.
// CHECK: scf.for
// CHECK: scf.for
// CHECK: arith.cmpi sge, %{{.*}}, %[[DATE]]
// CHECK: arith.cmpf olt, %{{.*}}, %[[PRICE]]
// CHECK: arith.addf %{{.*}}, %[[FEE]]

// The second root is the same function over the same offsets.
// CHECK-LABEL: func.func @meld_unit_1
// CHECK-SAME: %{{[^:]*}}: !llvm.ptr, %[[LITERALS_1:[^:]*]]: !llvm.ptr,
// CHECK-DAG: %[[AT_FEE_1:.*]] = llvm.getelementptr inbounds %[[LITERALS_1]][16]
// CHECK-DAG: %[[FEE_1:.*]] = llvm.load %[[AT_FEE_1]] invariant {{.*}} -> f64
// CHECK-DAG: %[[AT_PRICE_1:.*]] = llvm.getelementptr inbounds %[[LITERALS_1]][8]
// CHECK-DAG: %[[PRICE_1:.*]] = llvm.load %[[AT_PRICE_1]] invariant {{.*}} -> f64
// CHECK-DAG: %[[AT_DATE_1:.*]] = llvm.getelementptr inbounds %[[LITERALS_1]][0]
// CHECK-DAG: %[[DATE_1:.*]] = llvm.load %[[AT_DATE_1]] invariant {{.*}} -> i32
// CHECK: arith.cmpi sge, %{{.*}}, %[[DATE_1]]
// CHECK: arith.cmpf olt, %{{.*}}, %[[PRICE_1]]
// CHECK: arith.addf %{{.*}}, %[[FEE_1]]

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.extension_urn @boolean "urn:boolean"
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @gte in @comparison "gte:date_date"
  meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @and in @boolean "and:bool"
  meld.function @add in @arithmetic "add:fp64_fp64"

  meld.root names ["price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_shipdate", "l_extendedprice"]
        : !meld.relation<!meld.date, f64>

    %kept = meld.filter %lineitem {
    ^bb0(%shipdate: !meld.date, %price: f64):
      %from = meld.literal #meld.date<"1994-01-01">
      %ceiling = meld.literal 2.400000e+01 : f64
      %at_least = meld.call @gte(%shipdate, %from) : (!meld.date, !meld.date) -> i1
      %cheap = meld.call @lt(%price, %ceiling) : (f64, f64) -> i1
      %both = meld.call @and(%at_least, %cheap) : (i1, i1) -> i1
      meld.yield %both : i1
    }

    %prices = meld.project %kept {
    ^bb0(%shipdate: !meld.date, %price: f64):
      %fee = meld.literal 1.500000e+00 : f64
      %total = meld.call @add(%price, %fee) : (f64, f64) -> f64
      meld.yield %total : f64
    } : !meld.relation<f64>

    meld.yield %prices : !meld.relation<f64>
  }

  meld.root names ["price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_shipdate", "l_extendedprice"]
        : !meld.relation<!meld.date, f64>

    %kept = meld.filter %lineitem {
    ^bb0(%shipdate: !meld.date, %price: f64):
      %from = meld.literal #meld.date<"1995-01-01">
      %ceiling = meld.literal 2.500000e+01 : f64
      %at_least = meld.call @gte(%shipdate, %from) : (!meld.date, !meld.date) -> i1
      %cheap = meld.call @lt(%price, %ceiling) : (f64, f64) -> i1
      %both = meld.call @and(%at_least, %cheap) : (i1, i1) -> i1
      meld.yield %both : i1
    }

    %prices = meld.project %kept {
    ^bb0(%shipdate: !meld.date, %price: f64):
      %fee = meld.literal 2.500000e+00 : f64
      %total = meld.call @add(%price, %fee) : (f64, f64) -> f64
      meld.yield %total : f64
    } : !meld.relation<f64>

    meld.yield %prices : !meld.relation<f64>
  }
}
