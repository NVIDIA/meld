// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv | FileCheck %s
// RUN: meld-run %s --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// A key of two columns, a NULL on each side of the join, and a condition
// the equality is only part of.
//
//   shipment                 rate
//   region year weight       region year rate
//        1 2024     10            1 2024  1.5
//        1 2025     20            1 2024  2.5
//        2 2024     30            1 2025  3.5
//     NULL 2024     40            2 2023  4.5
//        3 2024     50         NULL 2024  5.5
//
// Agreeing on both columns leaves three pairs: 10 with 1.5 and with 2.5,
// and 20 with 3.5. Region 2 agrees on the region and not the year; region
// 3 reaches nothing; the two NULL regions pair with nothing, including
// each other.
//
// The condition then asks for a rate above two, which drops the pair of
// 10 with 1.5: the table is built on the equality alone.
//
//   weight rate
//       10  2.5
//       20  3.5

// CHECK: weight: double
// CHECK: rate: double

// CHECK: weight:
// CHECK: 10
// CHECK: 20

// CHECK: rate:
// CHECK: 2.5
// CHECK: 3.5

// Two rows in two columns, and nothing else: four values.
// RUN: meld-run %s --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=KEPT
// RUN: meld-run %s --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv --chunk-rows 1 --jobs 4 \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=KEPT

// KEPT: 4

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @boolean
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.function @equal in @comparison "equal:i32_i32"
  meld.function @gt in @comparison "gt:fp64_fp64"
  meld.function @and in @boolean "and:bool"

  meld.root names ["weight", "rate"] {
    %shipments = meld.named_table ["ops", "shipments"]
        columns ["s_region", "s_year", "s_weight"]
        : !meld.relation<!meld.nullable<i32>, i32, !meld.nullable<f64>>
    %rates = meld.named_table ["ops", "rates"]
        columns ["r_region", "r_year", "r_rate"]
        : !meld.relation<!meld.nullable<i32>, i32, !meld.nullable<f64>>

    %paired = meld.cross_join %shipments, %rates
        : !meld.relation<!meld.nullable<i32>, i32, !meld.nullable<f64>>,
          !meld.relation<!meld.nullable<i32>, i32, !meld.nullable<f64>>

    %matched = meld.filter %paired {
    ^bb0(%region: !meld.nullable<i32>, %year: i32, %weight: !meld.nullable<f64>,
         %rateRegion: !meld.nullable<i32>, %rateYear: i32, %rate: !meld.nullable<f64>):
      %sameRegion = meld.call @equal(%region, %rateRegion)
          : (!meld.nullable<i32>, !meld.nullable<i32>) -> !meld.nullable<i1>
      %sameYear = meld.call @equal(%year, %rateYear) : (i32, i32) -> i1
      %floor = meld.literal 2.0 : f64
      %worthIt = meld.call @gt(%rate, %floor)
          : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
      %both = meld.call @and(%sameRegion, %sameYear, %worthIt)
          : (!meld.nullable<i1>, i1, !meld.nullable<i1>) -> !meld.nullable<i1>
      meld.yield %both : !meld.nullable<i1>
    }

    %answer = meld.project %matched {
    ^bb0(%region: !meld.nullable<i32>, %year: i32, %weight: !meld.nullable<f64>,
         %rateRegion: !meld.nullable<i32>, %rateYear: i32, %rate: !meld.nullable<f64>):
      meld.yield %weight, %rate : !meld.nullable<f64>, !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>, !meld.nullable<f64>>

    meld.yield %answer : !meld.relation<!meld.nullable<f64>, !meld.nullable<f64>>
  }
}
