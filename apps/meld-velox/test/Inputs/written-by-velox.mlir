// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

meld.plan version "0.99.0" {
  meld.extension_urn @u3 "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.extension_urn @u2 "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.extension_urn @u1 "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml"
  meld.extension_urn @u0 "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @f0 in @u0 "gte:date_date"
  meld.function @f1 in @u0 "lt:date_date"
  meld.function @f2 in @u0 "between:fp64_fp64_fp64"
  meld.function @f3 in @u0 "lt:fp64_fp64"
  meld.function @f4 in @u1 "and:bool"
  meld.function @f5 in @u2 "multiply:fp64_fp64"
  meld.function @f6 in @u2 "sum:fp64"
  meld.function @f7 in @u3 "count:"
  meld.function @f8 in @u2 "min:fp64"

  meld.root names ["o0", "o1", "o2", "o3"] {
    %input = meld.named_table ["velox", "input"] columns ["i0", "i1", "i2", "i3", "i4"]
        : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>, !meld.nullable<f64>, !meld.nullable<f64>, !meld.nullable<!meld.date>>

    %r0 = meld.filter %input {
    ^bb0(%a0: !meld.nullable<i64>, %a1: !meld.nullable<f64>, %a2: !meld.nullable<f64>, %a3: !meld.nullable<f64>, %a4: !meld.nullable<!meld.date>):
      %v0 = meld.literal #meld.date<"1994-01-01">
      %v1 = meld.call @f0(%a4, %v0) : (!meld.nullable<!meld.date>, !meld.date) -> !meld.nullable<i1>
      %v2 = meld.literal #meld.date<"1995-01-01">
      %v3 = meld.call @f1(%a4, %v2) : (!meld.nullable<!meld.date>, !meld.date) -> !meld.nullable<i1>
      %v4 = meld.literal 0x3FA999999999999A : f64
      %v5 = meld.literal 0x3FB1EB851EB851EC : f64
      %v6 = meld.call @f2(%a3, %v4, %v5) : (!meld.nullable<f64>, f64, f64) -> !meld.nullable<i1>
      %v7 = meld.literal 0x4038000000000000 : f64
      %v8 = meld.call @f3(%a1, %v7) : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
      %v9 = meld.call @f4(%v1, %v3) : (!meld.nullable<i1>, !meld.nullable<i1>) -> !meld.nullable<i1>
      %v10 = meld.call @f4(%v9, %v6) : (!meld.nullable<i1>, !meld.nullable<i1>) -> !meld.nullable<i1>
      %v11 = meld.call @f4(%v10, %v8) : (!meld.nullable<i1>, !meld.nullable<i1>) -> !meld.nullable<i1>
      meld.yield %v11 : !meld.nullable<i1>
    }

    %r1 = meld.project %r0 {
    ^bb0(%a0: !meld.nullable<i64>, %a1: !meld.nullable<f64>, %a2: !meld.nullable<f64>, %a3: !meld.nullable<f64>, %a4: !meld.nullable<!meld.date>):
      %v12 = meld.call @f5(%a2, %a3) : (!meld.nullable<f64>, !meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %a0, %v12 : !meld.nullable<i64>, !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>>

    %r2 = meld.aggregate %r1 keys {
    ^bb0(%a0: !meld.nullable<i64>, %a1: !meld.nullable<f64>):
      meld.yield %a0 : !meld.nullable<i64>
    } measures {
    ^bb0(%a0: !meld.nullable<i64>, %a1: !meld.nullable<f64>):
      %v13 = meld.measure all @f6(%a1) : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %v14 = meld.measure all @f7() : () -> i64
      %v15 = meld.measure all @f8(%a1) : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %v13, %v14, %v15 : !meld.nullable<f64>, i64, !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>, i64, !meld.nullable<f64>>
    meld.yield %r2 : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>, i64, !meld.nullable<f64>>
  }
}
