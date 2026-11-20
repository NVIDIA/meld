// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --meld-to-execution-unit | FileCheck %s

// A value is read at its scheme's type and then made the column's: a date
// stored as an i16 is sign-extended, and a double stored as the i64 that
// holds its bits is reinterpreted.
// CHECK-LABEL: func.func @meld_unit_0
// CHECK: %[[DAYS:.*]] = func.call @meld_load_encoded_days({{.*}}) : ({{.*}}) -> i16
// CHECK: arith.extsi %[[DAYS]] : i16 to i32
// CHECK: %[[BITS:.*]]:2 = func.call @meld_load_encoded_nullable_bits({{.*}}) : ({{.*}}) -> (i64, i1)
// CHECK: arith.bitcast %[[BITS]]#0 : i64 to f64

codec.scheme @days : i16 chunk 1024 {
^bb0(%column: !codec.strided<i16>):
  %data = codec.raw %column node 0 : !codec.strided<i16>
  codec.channels %data : !codec.compact<i16>
}

codec.scheme @bits : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i64>
  %min, %bits, %packed = codec.bitpack %deltas node 1 : !codec.strided<i64>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i64>, !codec.per_chunk<i64>, !codec.per_chunk<i8>, !codec.words
}

meld.plan version "0.99.0" {
  meld.root names ["shipdate", "price"] {
    %t = meld.named_table ["lineitem"] columns ["l_shipdate", "l_extendedprice"]
        {codec.schemes = {l_shipdate = @days, l_extendedprice = @bits}}
        : !meld.relation<!meld.date, !meld.nullable<f64>>
    meld.yield %t : !meld.relation<!meld.date, !meld.nullable<f64>>
  }
}
