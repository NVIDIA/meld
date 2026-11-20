// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Sums over the answer `gpu-answer-on-device.mlir` writes, which are the
// same for the same rows in any order. A product of two of its columns, and
// a sum over the rows a key picks, are different sums for rows whose
// columns came apart.

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @lt in @comparison "lt:i64_i64"
  meld.function @multiply in @arithmetic "multiply:fp64_fp64"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @sum_i64 in @arithmetic "sum:i64"
  meld.function @count in @aggregate "count:"

  meld.root names ["groups", "suppliers", "lines", "weighted"] {
    %answer = meld.named_table ["answer"]
        columns ["supplier", "quantity", "lines", "dearest"]
        : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>, i64, !meld.nullable<f64>>

    %rows = meld.project %answer {
    ^bb0(%supplier: !meld.nullable<i64>, %quantity: !meld.nullable<f64>, %lines: i64,
         %dearest: !meld.nullable<f64>):
      %weighted = meld.call @multiply(%quantity, %dearest)
          : (!meld.nullable<f64>, !meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %supplier, %lines, %weighted : !meld.nullable<i64>, i64, !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<f64>>

    %sums = meld.aggregate %rows keys {
    ^bb0(%supplier: !meld.nullable<i64>, %lines: i64, %weighted: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%supplier: !meld.nullable<i64>, %lines: i64, %weighted: !meld.nullable<f64>):
      %groups = meld.measure all @count() : () -> i64
      %suppliers = meld.measure all @sum_i64(%supplier)
          : (!meld.nullable<i64>) -> !meld.nullable<i64>
      %all_lines = meld.measure all @sum_i64(%lines) : (i64) -> !meld.nullable<i64>
      %all_weighted = meld.measure all @sum(%weighted)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %groups, %suppliers, %all_lines, %all_weighted
          : i64, !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<f64>
    } : !meld.relation<i64, !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<f64>>

    meld.yield %sums
        : !meld.relation<i64, !meld.nullable<i64>, !meld.nullable<i64>, !meld.nullable<f64>>
  }

  meld.root names ["few_lines", "few_dearest"] {
    %answer = meld.named_table ["answer"]
        columns ["supplier", "lines", "dearest"]
        : !meld.relation<!meld.nullable<i64>, i64, !meld.nullable<f64>>

    %few = meld.filter %answer {
    ^bb0(%supplier: !meld.nullable<i64>, %lines: i64, %dearest: !meld.nullable<f64>):
      %limit = meld.literal 100 : i64
      %small = meld.call @lt(%supplier, %limit)
          : (!meld.nullable<i64>, i64) -> !meld.nullable<i1>
      meld.yield %small : !meld.nullable<i1>
    }

    %sums = meld.aggregate %few keys {
    ^bb0(%supplier: !meld.nullable<i64>, %lines: i64, %dearest: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%supplier: !meld.nullable<i64>, %lines: i64, %dearest: !meld.nullable<f64>):
      %few_lines = meld.measure all @sum_i64(%lines) : (i64) -> !meld.nullable<i64>
      %few_dearest = meld.measure all @sum(%dearest)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %few_lines, %few_dearest : !meld.nullable<i64>, !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>>

    meld.yield %sums : !meld.relation<!meld.nullable<i64>, !meld.nullable<f64>>
  }
}
