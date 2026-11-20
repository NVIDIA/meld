// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: %if cuda %{ meld-run %s --target gpu --gpu-block-size 1 --gpu-grid-size 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s %}

// The casts from and to a decimal that cannot fail: to a finer scale, to a
// double, and from an integer with room for its every value. A single GPU
// lane writes the rows in order. A decimal held in 128 bits comes to the
// double nearest it: 2^64 + 2049 is past halfway to 2^64 + 4096 only by
// the bit that narrowing it to 64 bits drops.

// CHECK: finer: decimal64(17, 4)
// CHECK: approximate: double
// CHECK: counted: decimal64(12, 2)
// CHECK: wide: double
// CHECK: huge: double
// CHECK: past: double
// CHECK: 17954.5500
// CHECK: 45983.1600
// CHECK: 17954.55
// CHECK: 45983.16
// CHECK: -7.00
// CHECK: -7.00
// CHECK: 17954.55
// CHECK: 45983.16
// CHECK: -1.2345678901234566e+29
// CHECK: 1.8446744073709556e+19

meld.plan version "0.99.0" {
  meld.root names ["finer", "approximate", "counted", "wide", "huge", "past"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_extendedprice"]
        : !meld.relation<!meld.decimal<15, 2>>

    %projected = meld.project %lineitem {
    ^bb0(%price: !meld.decimal<15, 2>):
      %finer = meld.cast %price : !meld.decimal<15, 2> to !meld.decimal<17, 4> failure error
      %approximate = meld.cast %price : !meld.decimal<15, 2> to f64 failure error
      %count = meld.literal -7 : i32
      %counted = meld.cast %count : i32 to !meld.decimal<12, 2> failure error
      %widened = meld.cast %price : !meld.decimal<15, 2> to !meld.decimal<38, 2> failure error
      %wide = meld.cast %widened : !meld.decimal<38, 2> to f64 failure error
      %hugeDecimal = meld.literal
          #meld.decimal<38, "-123456789012345678901234567890.12">
      %huge = meld.cast %hugeDecimal : !meld.decimal<38, 2> to f64 failure error
      %pastDecimal = meld.literal #meld.decimal<38, "18446744073709553665">
      %past = meld.cast %pastDecimal : !meld.decimal<38, 0> to f64 failure error
      meld.yield %finer, %approximate, %counted, %wide, %huge, %past
          : !meld.decimal<17, 4>, f64, !meld.decimal<12, 2>, f64, f64, f64
    } : !meld.relation<!meld.decimal<17, 4>, f64, !meld.decimal<12, 2>, f64, f64, f64>

    %first = meld.fetch %projected offset 0 count 2
        : !meld.relation<!meld.decimal<17, 4>, f64, !meld.decimal<12, 2>, f64, f64, f64>
    meld.yield %first
        : !meld.relation<!meld.decimal<17, 4>, f64, !meld.decimal<12, 2>, f64, f64, f64>
  }
}
