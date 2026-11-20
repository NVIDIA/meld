// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s --cse | FileCheck %s

// Two scans of one table reading one column, which is what a self-join
// comes to and what a pass folding equal operations together would reach
// for. The relations are equal and the scans are still two: which input a
// scan is, is where it stands among them, so one in place of both is a
// root `meld.root` turns away. The scan is not `Pure`, which is what says
// so to CSE rather than leaving it to be caught after the fact.

// CHECK-COUNT-2: meld.named_table ["t"] columns ["x"]
// CHECK-NOT: meld.named_table

meld.plan version "0.99.0" {
  meld.root names ["x", "y"] {
    %left = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %right = meld.named_table ["t"] columns ["x"] : !meld.relation<i32>
    %paired = meld.cross_join %left, %right : !meld.relation<i32>, !meld.relation<i32>
    meld.yield %paired : !meld.relation<i32, i32>
  }
}
