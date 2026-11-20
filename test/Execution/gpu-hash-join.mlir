// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// The joins that agree on a key, on the GPU, over the plans the CPU runs.
// A lane is a row of the probe side; the table is built on the host and
// copied over, or built on the card where the build side's keys are
// there, read by every lane and written by none.
//
// What a lane writes it claims, and nothing decides which lane claims
// first, so what comes back is not in an order: these check how many rows
// a pairing is, and the CPU runs check the values.

// Six pairs in two columns, so twelve values.
// RUN: meld-run %S/hash-join.mlir --target gpu \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join.mlir --check-prefix=PAIRS

// One lane for the whole table, and a grid far wider than the orders,
// where most lanes have no row to probe with.
// RUN: meld-run %S/hash-join.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join.mlir --check-prefix=PAIRS
// RUN: meld-run %S/hash-join.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 16 --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join.mlir --check-prefix=PAIRS

// And the build side in fragments, where a row id says which fragment as
// well as which row.
// RUN: meld-run %S/hash-join.mlir --target gpu --chunk-rows 2 \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join.mlir --check-prefix=PAIRS

// And with the tables on the card, where the table is built there, by
// the run or before it.
// RUN: meld-run %S/hash-join.mlir --target gpu --device-inputs \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join.mlir --check-prefix=PAIRS
// RUN: meld-run %S/hash-join.mlir --target gpu --device-inputs --build-joins-first \
// RUN:   --chunk-rows 2 --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join.mlir --check-prefix=PAIRS

// A key of two columns with NULLs in both, and a condition the equality
// is only one conjunct of, so that the lanes are left deciding pairs the
// table handed them and did not vouch for.
// RUN: meld-run %S/hash-join-keys.mlir --target gpu \
// RUN:   --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join-keys.mlir --check-prefix=KEPT
// RUN: meld-run %S/hash-join-keys.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 16 --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join-keys.mlir --check-prefix=KEPT
// RUN: meld-run %S/hash-join-keys.mlir --target gpu --chunk-rows 1 \
// RUN:   --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join-keys.mlir --check-prefix=KEPT
// RUN: meld-run %S/hash-join-keys.mlir --target gpu --device-inputs \
// RUN:   --table ops.shipments=%S/Inputs/shipments.csv \
// RUN:   --table ops.rates=%S/Inputs/rates.csv \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join-keys.mlir --check-prefix=KEPT
