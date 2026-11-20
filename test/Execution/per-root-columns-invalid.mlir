// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Two roots reading the one column of the one table at two types. A table
// is bound once per name, so there is no file that could answer both: it
// is the plan that is wrong, and it is said before anything is read.
// RUN: not meld-run %s --table t=%S/Inputs/lineitem.csv 2>&1 | FileCheck %s

// CHECK: two scans read column 'l_quantity' of table 't' at different types, double and int64

meld.plan version "0.99.0" {
  meld.root names ["quantity"] {
    %t = meld.named_table ["t"] columns ["l_quantity"] : !meld.relation<f64>
    meld.yield %t : !meld.relation<f64>
  }

  meld.root names ["quantity"] {
    %t = meld.named_table ["t"] columns ["l_quantity"] : !meld.relation<i64>
    meld.yield %t : !meld.relation<i64>
  }
}
