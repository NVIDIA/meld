// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: not meld-run %s 2>&1 | FileCheck %s --check-prefix=UNBOUND
// RUN: not meld-run %s --table t=%S/Inputs/nulls-where-promised-none.csv \
// RUN:   2>&1 | FileCheck %s --check-prefix=NULLS
// RUN: not meld-run %s --table t=%S/Inputs/lineitem.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRONG-FILE

// A table nobody bound is a command line to correct, so it is reported and
// the driver stops of its own accord.
// UNBOUND: no file bound to table 't'; pass --table t=<path>

// A file that does not answer to the plan is the store disagreeing with
// itself, so reading it ends the process.
// NULLS: LLVM ERROR: reading {{.*}}nulls-where-promised-none.csv: the plan reads column 'a' as a type with no NULLs, and it has 1 of them

// A table may hold more columns than the plan reads, and in another order,
// but not fewer.
// WRONG-FILE: LLVM ERROR: reading {{.*}}lineitem.csv: the plan reads a column 'a' the table does not have

meld.plan version "0.99.0" {
  meld.root names ["a", "b"] {
    %t = meld.named_table ["t"] columns ["a", "b"] : !meld.relation<i64, i64>
    meld.yield %t : !meld.relation<i64, i64>
  }
}
