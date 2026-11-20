// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Two roots reading the one column, one of them promising it has no NULLs
// and the file having one.
//
// What is bound for both roots has to admit the NULL, or neither root
// could read the column at all. That makes the promise something only the
// root that made it can be held to, and it is: a root is checked against
// the values when it reads them, not against the schema the table was
// bound under. Whichever root is reached first is where it is caught, so
// the message names the table rather than the root.
// RUN: not meld-run %s --table t=%S/Inputs/lineitem-returns.csv 2>&1 \
// RUN:   | FileCheck %s

// CHECK: LLVM ERROR: reading table 't': the plan reads column 'l_quantity' as a type with no NULLs, and it has 1 of them

meld.plan version "0.99.0" {
  meld.root names ["quantity"] {
    %t = meld.named_table ["t"] columns ["l_quantity"]
        : !meld.relation<!meld.nullable<f64>>
    meld.yield %t : !meld.relation<!meld.nullable<f64>>
  }

  meld.root names ["quantity"] {
    %t = meld.named_table ["t"] columns ["l_quantity"] : !meld.relation<f64>
    meld.yield %t : !meld.relation<f64>
  }
}
