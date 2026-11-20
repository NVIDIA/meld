// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Only the table a root reads first is dealt out between the calls. Every
// other goes to each call whole, and that it does so for a table of more
// than one fragment is not shown yet, so such a table is turned away
// rather than read in part.
//
// A file large enough to arrive in more than one batch is what reaches
// this: `--chunk-rows` fragments the first table only, so nothing a flag
// says can put the inner side in two fragments.

// RUN: { echo "o_orderkey,o_custkey"; seq 1 120000 | awk '{print $1","$1*7}'; } > %t.csv
// RUN: not meld-run %s --table tpch.orders=%t.csv 2>&1 | FileCheck %s

// CHECK: no support for reading 'tpch.orders' in {{[0-9]+}} fragments

// And fragmenting the first table finer leaves the plan read, which is
// what says the fragmenting falls there and not on the inner side: five
// orders paired with all five of themselves, in twenty-five rows of two
// columns.
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --chunk-rows 1 --jobs 4 \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=PAIRS

// PAIRS: 50

meld.plan version "0.99.0" {
  meld.root names ["a", "b"] {
    %left = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey"] : !meld.relation<i64>
    %right = meld.named_table ["tpch", "orders"]
        columns ["o_custkey"] : !meld.relation<i64>

    %paired = meld.cross_join %left, %right
        : !meld.relation<i64>, !meld.relation<i64>

    meld.yield %paired : !meld.relation<i64, i64>
  }
}
