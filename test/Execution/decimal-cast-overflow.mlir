// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/decimal-cast-fits.csv | FileCheck %s
// RUN: not meld-run %s --table t=%S/Inputs/decimal-cast-overflow-finer.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/decimal-cast-overflow-narrower.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/decimal-cast-overflow-integer.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: %if cuda %{ meld-run %s --target gpu --gpu-block-size 1 --gpu-grid-size 1 \
// RUN:   --table t=%S/Inputs/decimal-cast-fits.csv | FileCheck %s %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/decimal-cast-overflow-finer.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/decimal-cast-overflow-narrower.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/decimal-cast-overflow-integer.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}

// Casts to fewer whole digits than their input may have, which Meld lowers
// with a check on each row. TPC-H Q11 casts a DECIMAL(38,2) sum to
// DECIMAL(38,12): 36 whole digits into 26. A value that fits comes out
// rescaled, in 128 bits or narrowed to 64, and a NULL stays NULL. A value
// that does not fit is reported as an overflow. Each failing input
// overflows one cast: 27 whole digits past the first's 26, 15 past the
// second's 14, and an integer of 14 digits past the third's 13.

// CHECK: ----
// CHECK: finer:
// CHECK: 1234.560000000000
// CHECK: null
// CHECK: -99999999999999.990000000000
// CHECK: narrower:
// CHECK: 1234.5600
// CHECK: null
// CHECK: -99999999999999.9900
// CHECK: counted:
// CHECK: 7.00
// CHECK: -3.00
// CHECK: 9999999999999.00

// OVERFLOW: error: an arithmetic came to more than its result holds

meld.plan version "0.99.0" {
  meld.root names ["finer", "narrower", "counted"] {
    %t = meld.named_table ["t"] columns ["x", "n"]
        : !meld.relation<!meld.nullable<!meld.decimal<38, 2>>, i64>

    %projected = meld.project %t {
    ^bb0(%x: !meld.nullable<!meld.decimal<38, 2>>, %n: i64):
      %finer = meld.cast %x : !meld.nullable<!meld.decimal<38, 2>>
          to !meld.nullable<!meld.decimal<38, 12>> failure error
      %narrower = meld.cast %x : !meld.nullable<!meld.decimal<38, 2>>
          to !meld.nullable<!meld.decimal<18, 4>> failure error
      %counted = meld.cast %n : i64 to !meld.decimal<15, 2> failure error
      meld.yield %finer, %narrower, %counted
          : !meld.nullable<!meld.decimal<38, 12>>, !meld.nullable<!meld.decimal<18, 4>>,
            !meld.decimal<15, 2>
    } : !meld.relation<!meld.nullable<!meld.decimal<38, 12>>,
                       !meld.nullable<!meld.decimal<18, 4>>, !meld.decimal<15, 2>>

    meld.yield %projected
        : !meld.relation<!meld.nullable<!meld.decimal<38, 12>>,
                         !meld.nullable<!meld.decimal<18, 4>>, !meld.decimal<15, 2>>
  }
}
