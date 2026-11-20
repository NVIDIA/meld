// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A join whose answer is larger than the room it is first given, which is
// what the room being grown rather than bounded is for.
//
// The build side is skewed: key 1 holds four rows and keys 2, 3 and 4 hold
// one each, so a bucket holds two rows on average and the fullest holds
// four. Every one of the three probing rows carries key 1, so every one of
// them meets that fullest bucket and the answer is twelve rows where the
// average said six.
//
// Sizing it at the fullest bucket from the start would have made room for
// twelve and used all of it — but it would have made the same room for a
// probe side that never mentions key 1 and answers with nothing, which is
// the case this policy is for. Here the first attempt runs out, says that
// twelve rows were claimed, and the second is given exactly that.

// RUN: meld-run %s --table tpch.orders=%S/Inputs/skewed-orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/skewed-orderlines.csv | FileCheck %s

// The build side in several fragments, and the probe side dealt out between
// several calls, so that the room is grown per launch rather than once.
// RUN: meld-run %s --table tpch.orders=%S/Inputs/skewed-orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/skewed-orderlines.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s

// CHECK: custkey: int64 not null
// CHECK: quantity: int64 not null

// Each of the three customers reaches each of the four rows of key 1, in
// the order the build side was walked.

// CHECK: custkey:
// CHECK: 7
// CHECK: 7
// CHECK: 7
// CHECK: 7
// CHECK: 8
// CHECK: 8
// CHECK: 8
// CHECK: 8
// CHECK: 9
// CHECK: 9
// CHECK: 9
// CHECK: 9

// CHECK: quantity:
// CHECK: 10
// CHECK: 20
// CHECK: 30
// CHECK: 40
// CHECK: 10
// CHECK: 20
// CHECK: 30
// CHECK: 40
// CHECK: 10
// CHECK: 20
// CHECK: 30
// CHECK: 40

// And no more than those: twelve rows in two columns is twenty-four values,
// which is what says the rows the first attempt had nowhere to put came
// back rather than being dropped on the floor.
// RUN: meld-run %s --table tpch.orders=%S/Inputs/skewed-orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/skewed-orderlines.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=PAIRS
// RUN: meld-run %s --table tpch.orders=%S/Inputs/skewed-orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/skewed-orderlines.csv \
// RUN:   --chunk-rows 1 --jobs 4 \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=PAIRS

// PAIRS: 24

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["custkey", "quantity"] {
    %orders = meld.named_table ["tpch", "orders"]
        columns ["o_orderkey", "o_custkey"] : !meld.relation<i64, i64>
    %lines = meld.named_table ["tpch", "orderlines"]
        columns ["l_orderkey", "l_quantity"] : !meld.relation<i64, i64>

    %paired = meld.cross_join %orders, %lines
        : !meld.relation<i64, i64>, !meld.relation<i64, i64>

    %matched = meld.filter %paired {
    ^bb0(%orderkey: i64, %custkey: i64, %key: i64, %quantity: i64):
      %same = meld.call @equal(%orderkey, %key) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %answer = meld.project %matched {
    ^bb0(%orderkey: i64, %custkey: i64, %key: i64, %quantity: i64):
      meld.yield %custkey, %quantity : i64, i64
    } : !meld.relation<i64, i64>

    meld.yield %answer : !meld.relation<i64, i64>
  }
}
