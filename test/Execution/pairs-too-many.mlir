// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: not meld-run %s \
// RUN:   --table w0=%S/Inputs/counting.csv \
// RUN:   --table w1=%S/Inputs/counting.csv \
// RUN:   --table w2=%S/Inputs/counting.csv \
// RUN:   --table w3=%S/Inputs/counting.csv \
// RUN:   --table w4=%S/Inputs/counting.csv \
// RUN:   --table w5=%S/Inputs/counting.csv \
// RUN:   --table w6=%S/Inputs/counting.csv \
// RUN:   --table w7=%S/Inputs/counting.csv \
// RUN:   --table w8=%S/Inputs/counting.csv \
// RUN:   --jobs 1 2>&1 | FileCheck %s

// A pairing of nine tables of 256 rows, which is more pairs than a count
// of rows holds: 256 to the ninth is about 4.7e21 and an int64 stops
// a little past 9.2e18. The rows a call may answer with is what sizes its
// output buffers, so there is no buffer to allocate here and the launch is
// refused before anything is written.
//
// Refused rather than sized to the largest number there is, which is what
// a saturating count would have asked for: a buffer nothing can allocate
// is an out-of-memory error naming a number nobody asked for, and the
// plan's own arithmetic is the thing worth reporting.

// CHECK: makes more rows than a count of them holds

meld.plan version "0.99.0" {
  meld.root names ["k"] {
    %t0 = meld.named_table ["w0"] columns ["k"] : !meld.relation<i64>
    %t1 = meld.named_table ["w1"] columns ["k"] : !meld.relation<i64>
    %t2 = meld.named_table ["w2"] columns ["k"] : !meld.relation<i64>
    %t3 = meld.named_table ["w3"] columns ["k"] : !meld.relation<i64>
    %t4 = meld.named_table ["w4"] columns ["k"] : !meld.relation<i64>
    %t5 = meld.named_table ["w5"] columns ["k"] : !meld.relation<i64>
    %t6 = meld.named_table ["w6"] columns ["k"] : !meld.relation<i64>
    %t7 = meld.named_table ["w7"] columns ["k"] : !meld.relation<i64>
    %t8 = meld.named_table ["w8"] columns ["k"] : !meld.relation<i64>
    %p1 = meld.cross_join %t0, %t1 : !meld.relation<i64>, !meld.relation<i64>
    %p2 = meld.cross_join %p1, %t2 : !meld.relation<i64, i64>, !meld.relation<i64>
    %p3 = meld.cross_join %p2, %t3 : !meld.relation<i64, i64, i64>, !meld.relation<i64>
    %p4 = meld.cross_join %p3, %t4 : !meld.relation<i64, i64, i64, i64>, !meld.relation<i64>
    %p5 = meld.cross_join %p4, %t5 : !meld.relation<i64, i64, i64, i64, i64>, !meld.relation<i64>
    %p6 = meld.cross_join %p5, %t6 : !meld.relation<i64, i64, i64, i64, i64, i64>, !meld.relation<i64>
    %p7 = meld.cross_join %p6, %t7 : !meld.relation<i64, i64, i64, i64, i64, i64, i64>, !meld.relation<i64>
    %p8 = meld.cross_join %p7, %t8 : !meld.relation<i64, i64, i64, i64, i64, i64, i64, i64>, !meld.relation<i64>
    %answer = meld.project %p8 {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %a4: i64, %a5: i64, %a6: i64, %a7: i64, %a8: i64):
      meld.yield %a0 : i64
    } : !meld.relation<i64>

    meld.yield %answer : !meld.relation<i64>
  }
}
