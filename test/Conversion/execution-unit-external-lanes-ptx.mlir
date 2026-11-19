// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: nvptx
// RUN: meld-run %s --print-ptx --lanes=external | FileCheck %s

// A unit compiled with external lanes is called from a kernel that the caller
// launches. The PTX therefore has the unit as a function and not as a kernel
// entry, and leaves meld_thread_rows for the caller to define.

// CHECK-NOT: .entry meld_unit_0
// CHECK-DAG: .extern .func {{.*}}meld_thread_rows
// CHECK-DAG: .visible .func meld_unit_0
// CHECK-NOT: .entry meld_unit_0

meld.plan version "0.99.0" {
  meld.root names ["x"] {
    %t = meld.named_table ["t"] columns ["x"] : !meld.relation<i64>
    %p = meld.project %t {
    ^bb0(%x: i64):
      meld.yield %x : i64
    } : !meld.relation<i64>
    meld.yield %p : !meld.relation<i64>
  }
}
