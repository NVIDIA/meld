// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t=%S/Inputs/integer-cast-fits.csv | FileCheck %s
// RUN: not meld-run %s --table t=%S/Inputs/integer-cast-overflow-above.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/integer-cast-overflow-below.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: not meld-run %s --table t=%S/Inputs/integer-cast-overflow-wide.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW
// RUN: %if cuda %{ meld-run %s --target gpu --gpu-block-size 1 --gpu-grid-size 1 \
// RUN:   --table t=%S/Inputs/integer-cast-fits.csv | FileCheck %s %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/integer-cast-overflow-above.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/integer-cast-overflow-below.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}
// RUN: %if cuda %{ not meld-run %s --target gpu \
// RUN:   --table t=%S/Inputs/integer-cast-overflow-wide.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OVERFLOW %}

// Casts to a narrower integer, which Meld lowers with a check on each row.
// DuckDB narrows the keys of an aggregate to the fewest bytes its statistics
// say hold them, an INTEGER of 1 to 7 to a TINYINT. Values up to the limits
// of the narrower type come out exact, and a NULL stays NULL. One past a
// limit, above or below, is reported as an overflow.

// CHECK: ----
// CHECK: small:
// CHECK: 127
// CHECK: null
// CHECK: -128
// CHECK: middle:
// CHECK: 2147483647
// CHECK: 7
// CHECK: -2147483648

// OVERFLOW: error: an arithmetic came to more than its result holds

meld.plan version "0.99.0" {
  meld.root names ["small", "middle"] {
    %t = meld.named_table ["t"] columns ["x", "w"]
        : !meld.relation<!meld.nullable<i32>, i64>

    %projected = meld.project %t {
    ^bb0(%x: !meld.nullable<i32>, %w: i64):
      %small = meld.cast %x : !meld.nullable<i32> to !meld.nullable<i8> failure error
      %middle = meld.cast %w : i64 to i32 failure error
      meld.yield %small, %middle : !meld.nullable<i8>, i32
    } : !meld.relation<!meld.nullable<i8>, i32>

    meld.yield %projected : !meld.relation<!meld.nullable<i8>, i32>
  }
}
