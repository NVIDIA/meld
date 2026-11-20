// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv | FileCheck %s
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --chunk-rows 2 --jobs 1 | FileCheck %s
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// A table joined to itself on its own key, which is two scans of it and
// not one scan used twice. The difference is not a style: which input a
// scan is, is where it stands among them, so one scan on both sides is a
// scan with two positions and `meld.root` turns it away. Written this
// way there are two inputs, the left dealt out between the calls and the
// right going to each whole, and the table is built over the right like
// any other build side.
//
// It is worth a test of its own because it is what TPC-H asks for: Q21
// reads `lineitem` three times against itself on `l_orderkey` and Q17
// reads it twice on `l_partkey`, so a self-join is not a corner of the
// workload.
//
// Every order's key equals its own and no other's, so the answer is the
// five orders with their own customers beside them.

// CHECK: orderkey: int64 not null
// CHECK: custkey: int64 not null

// CHECK: orderkey:
// CHECK: 1
// CHECK: 2
// CHECK: 3
// CHECK: 4
// CHECK: 5

// CHECK: custkey:
// CHECK: 2
// CHECK: 1
// CHECK: 2
// CHECK: 3
// CHECK: 1

// Five rows in two columns and nothing else, a key reaching its own row
// and no other being the whole of what the table is for here.
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=MATCHED
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --chunk-rows 1 --jobs 4 \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=MATCHED

// MATCHED: 10

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["orderkey", "custkey"] {
    %probe = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey"] : !meld.relation<i64>
    %build = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey", "o_custkey"] : !meld.relation<i64, i64>

    %paired = meld.cross_join %probe, %build
        : !meld.relation<i64>, !meld.relation<i64, i64>

    %matched = meld.filter %paired {
    ^bb0(%orderkey: i64, %key: i64, %custkey: i64):
      %same = meld.call @equal(%orderkey, %key) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %answer = meld.project %matched {
    ^bb0(%orderkey: i64, %key: i64, %custkey: i64):
      meld.yield %orderkey, %custkey : i64, i64
    } : !meld.relation<i64, i64>

    meld.yield %answer : !meld.relation<i64, i64>
  }
}
