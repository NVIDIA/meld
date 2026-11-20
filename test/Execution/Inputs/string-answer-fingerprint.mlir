// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Sums over the answer `gpu-group-by-varchar.mlir` writes, the same for the
// same rows in any order. The total a key picks out is wrong for keys whose
// bytes or totals came apart.

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @equal in @comparison "equal:any_any"
  meld.function @sum in @arithmetic "sum:i64"
  meld.function @count in @aggregate "count:"

  meld.root names ["groups", "total", "picked"] {
    %answer = meld.named_table ["answer"] columns ["supplier", "quantity"]
        : !meld.relation<!meld.nullable<!meld.varchar>, !meld.nullable<i64>>

    %rows = meld.project %answer {
    ^bb0(%supplier: !meld.nullable<!meld.varchar>, %quantity: !meld.nullable<i64>):
      %wanted = meld.literal #meld.string<"supplier#1234">
      %is_wanted = meld.call @equal(%supplier, %wanted)
          : (!meld.nullable<!meld.varchar>, !meld.string) -> !meld.nullable<i1>
      %zero = meld.literal 0 : i64
      %none = meld.cast %zero : i64 to !meld.nullable<i64> failure error
      %picked = meld.if_then {
        meld.yield %is_wanted : !meld.nullable<i1>
      } then { meld.yield %quantity : !meld.nullable<i64> }
        else { meld.yield %none : !meld.nullable<i64> }
      meld.yield %quantity, %picked : !meld.nullable<i64>, !meld.nullable<i64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<i64>>

    %sums = meld.aggregate %rows keys {
    ^bb0(%quantity: !meld.nullable<i64>, %picked: !meld.nullable<i64>):
      meld.yield
    } measures {
    ^bb0(%quantity: !meld.nullable<i64>, %picked: !meld.nullable<i64>):
      %groups = meld.measure all @count() : () -> i64
      %total = meld.measure all @sum(%quantity) : (!meld.nullable<i64>) -> !meld.nullable<i64>
      %all_picked = meld.measure all @sum(%picked)
          : (!meld.nullable<i64>) -> !meld.nullable<i64>
      meld.yield %groups, %total, %all_picked : i64, !meld.nullable<i64>, !meld.nullable<i64>
    } : !meld.relation<i64, !meld.nullable<i64>, !meld.nullable<i64>>

    meld.yield %sums : !meld.relation<i64, !meld.nullable<i64>, !meld.nullable<i64>>
  }
}
