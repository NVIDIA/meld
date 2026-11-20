// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// The joins on the GPU, over the plans the CPU runs. A lane is a row of
// the table the join reads first and runs that row against the whole of
// the other, so the pairs are dealt out between lanes exactly as rows
// are. That is also why only the first table is fragmented between
// launches: a lane has to be able to reach every row it might pair with.
//
// A lane claims its output row as it writes it and nothing decides which
// lane gets there first, so what a pairing comes back in is not an order.
// What is checked of one here is how many rows it is; the values are the
// CPU runs' to check, and the aggregating plan below checks values here
// because its answer does not depend on the order either.

// Five orders against three customers is fifteen pairs, in two columns,
// so thirty values printed. Nothing dropped by two lanes claiming one
// row, and nothing left over from the rows of the buffer no lane wrote.
// RUN: meld-run %S/cross-join.mlir --target gpu \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=PAIRS

// One lane for the whole table, and a grid wider than the orders, where
// most lanes have no row to start a pair from.
// RUN: meld-run %S/cross-join.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=PAIRS
// RUN: meld-run %S/cross-join.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 16 --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=PAIRS

// PAIRS: 30

// The filter above the pairing keeps one pair per order, so five rows in
// two columns come back however the lanes were spread.
// RUN: meld-run %S/inner-join.mlir --target gpu \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=MATCHED
// RUN: meld-run %S/inner-join.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 16 --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %s --check-prefix=MATCHED

// MATCHED: 10

// Aggregating over a join, which is a lane folding its own pairs and the
// runtime folding what the lanes leave. A lane with no order to its name
// starts no pair and writes nothing, which is the same question asked of
// the table the join reads first — and the reason it is worth asking of a
// grid far wider than the five orders.
// RUN: meld-run %S/join-aggregate.mlir --target gpu \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   | FileCheck %S/join-aggregate.mlir
// RUN: meld-run %S/join-aggregate.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 16 --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   | FileCheck %S/join-aggregate.mlir
// RUN: meld-run %S/join-aggregate.mlir --target gpu --chunk-rows 2 \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.customer=%S/Inputs/customer.csv \
// RUN:   | FileCheck %S/join-aggregate.mlir
