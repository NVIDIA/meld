// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// The filter keeps nothing, so no row reaches the aggregate and no group
// is ever made. A grouped aggregation answers with no rows at all, which
// is where it parts company with one that groups by nothing: there is no
// group to answer for, rather than one group that saw nothing.

// CHECK: flag: int8 not null
// CHECK: total: double
// CHECK-NOT: {{[0-9]}}

meld.plan version "0.99.0" {
  meld.extension_urn @comparison "urn:comparison"
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @sum in @arithmetic "sum:fp64"

  meld.root names ["flag", "total"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_quantity"]
        : !meld.relation<i8, !meld.nullable<f64>>

    %none = meld.filter %lineitem {
    ^bb0(%flag: i8, %quantity: !meld.nullable<f64>):
      %impossible = meld.literal -1.0 : f64
      %keep = meld.call @lt(%quantity, %impossible)
          : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
      meld.yield %keep : !meld.nullable<i1>
    }

    %grouped = meld.aggregate %none keys {
    ^bb0(%flag: i8, %quantity: !meld.nullable<f64>):
      meld.yield %flag : i8
    } measures {
    ^bb0(%flag: i8, %quantity: !meld.nullable<f64>):
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %total : !meld.nullable<f64>
    } : !meld.relation<i8, !meld.nullable<f64>>

    meld.yield %grouped : !meld.relation<i8, !meld.nullable<f64>>
  }
}
