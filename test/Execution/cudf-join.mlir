// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cudf
//
// The joins through cuDF, over the plans the CPU runs, and checked against
// the CPU's own answers: the same pairs, in the same order.
//
// A pairing is cuDF's cross join, which pairs the left outside and the
// right inside as Meld's loop nest does. A pairing a filter narrows by key
// is cuDF's hash join instead, which answers with the pairs in whatever
// order its table found them; the runner orders them by the probing row
// and then the build row, which is each probing row in turn with its
// partners in the order the build side was read. The filter's condition
// still runs over the pairs, since the keys are only part of what it may
// ask for.
//
// RUN: meld-run %S/cross-join.mlir --target cudf \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv | FileCheck %S/cross-join.mlir
// RUN: meld-run %S/inner-join.mlir --target cudf \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv | FileCheck %S/inner-join.mlir
// RUN: meld-run %S/join-aggregate.mlir --target cudf \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv | FileCheck %S/join-aggregate.mlir
// RUN: meld-run %S/hash-join.mlir --target cudf \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv | FileCheck %S/hash-join.mlir
// RUN: meld-run %S/hash-join-self.mlir --target cudf \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv | FileCheck %S/hash-join-self.mlir
// RUN: meld-run %S/hash-join-skewed.mlir --target cudf \
// RUN:   --table tpch.orders=%S/Inputs/skewed-orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/skewed-orderlines.csv \
// RUN:   | FileCheck %S/hash-join-skewed.mlir

// Two key columns, a NULL on each side that pairs with nothing, the other
// NULL included, and a condition the equality is only part of.
//
// RUN: meld-run %S/hash-join-keys.mlir --target cudf \
// RUN:   --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv | FileCheck %S/hash-join-keys.mlir
// RUN: meld-run %S/hash-join-keys.mlir --target cudf \
// RUN:   --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join-keys.mlir --check-prefix=KEPT

// Nine tables joined by key one after another, each join probing with
// what the last one answered.
//
// RUN: meld-run %S/hash-join-sizing.mlir --target cudf \
// RUN:   --table w0=%S/Inputs/counting.csv --table w1=%S/Inputs/counting.csv \
// RUN:   --table w2=%S/Inputs/counting.csv --table w3=%S/Inputs/counting.csv \
// RUN:   --table w4=%S/Inputs/counting.csv --table w5=%S/Inputs/counting.csv \
// RUN:   --table w6=%S/Inputs/counting.csv --table w7=%S/Inputs/counting.csv \
// RUN:   --table w8=%S/Inputs/counting.csv | FileCheck %S/hash-join-sizing.mlir

// The same nine tables paired with no key. cuDF holds every pairing it
// makes, and refuses the first one with more rows than a column of its
// holds rather than letting the count wrap.
//
// RUN: not meld-run %S/pairs-too-many.mlir --target cudf \
// RUN:   --table w0=%S/Inputs/counting.csv --table w1=%S/Inputs/counting.csv \
// RUN:   --table w2=%S/Inputs/counting.csv --table w3=%S/Inputs/counting.csv \
// RUN:   --table w4=%S/Inputs/counting.csv --table w5=%S/Inputs/counting.csv \
// RUN:   --table w6=%S/Inputs/counting.csv --table w7=%S/Inputs/counting.csv \
// RUN:   --table w8=%S/Inputs/counting.csv 2>&1 | FileCheck %s --check-prefix=TOOMANY

// TOOMANY: the pairing of 16777216 rows with 256 makes more rows than a cuDF column holds

// COUNT(*) over a pairing, which reads no column of either table. cuDF has
// no table of no columns to pair, so the pairing is a count and nothing
// else: five orders against three customers.
//
// RUN: meld-run %s --target cudf --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv | FileCheck %s --check-prefix=COUNT
// RUN: meld-run %s --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv | FileCheck %s --check-prefix=COUNT

// COUNT: pairs: int64 not null
// COUNT: 15

meld.plan version "0.99.0" {
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @count in @aggregate "count:"

  meld.root names ["pairs"] {
    %orders = meld.named_table ["tpch", "orders"] columns [] : !meld.relation<>
    %customer = meld.named_table ["tpch", "customer"] columns [] : !meld.relation<>

    %paired = meld.cross_join %orders, %customer : !meld.relation<>, !meld.relation<>

    %total = meld.aggregate %paired keys {
    ^bb0:
      meld.yield
    } measures {
    ^bb0:
      %pairs = meld.measure all @count() : () -> i64
      meld.yield %pairs : i64
    } : !meld.relation<i64>

    meld.yield %total : !meld.relation<i64>
  }
}
