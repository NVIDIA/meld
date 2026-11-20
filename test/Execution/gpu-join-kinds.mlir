// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// The kinds of meld.join on the GPU. One lane runs the left's rows in
// order, so its answers are the CPU's, row for row.
// RUN: meld-run %S/join-kinds.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.rn=%S/Inputs/join-right-null.csv | FileCheck %S/join-kinds.mlir

// The same of the null-safe joins, whose tables keep the NULL keys.
// RUN: meld-run %S/null-safe-join.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t.l=%S/Inputs/null-safe-left.csv \
// RUN:   --table t.r=%S/Inputs/null-safe-right.csv | FileCheck %S/null-safe-join.mlir

// With the inputs on the card the tables are built there, by kernels of
// their own that count and keep the NULL keys as the host's build does.
// RUN: meld-run %S/join-kinds.mlir --target gpu --device-inputs --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.rn=%S/Inputs/join-right-null.csv | FileCheck %S/join-kinds.mlir
// RUN: meld-run %S/null-safe-join.mlir --target gpu --device-inputs --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t.l=%S/Inputs/null-safe-left.csv \
// RUN:   --table t.r=%S/Inputs/null-safe-right.csv | FileCheck %S/null-safe-join.mlir

// The decimal keys, whose 128-bit ones the card's build buckets by their
// low word as the host's does.
// RUN: meld-run %S/decimal-join.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t.l=%S/Inputs/decimal-join-left.csv \
// RUN:   --table t.r=%S/Inputs/decimal-join-right.csv | FileCheck %S/decimal-join.mlir
// RUN: meld-run %S/decimal-join.mlir --target gpu --device-inputs --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t.l=%S/Inputs/decimal-join-left.csv \
// RUN:   --table t.r=%S/Inputs/decimal-join-right.csv | FileCheck %S/decimal-join.mlir

// A mark against one part of a build side, its table built on the card or
// built before the run.
// RUN: meld-run %S/mark-join-whole-build-side.mlir --target gpu --device-inputs \
// RUN:   --gpu-block-size 1 --gpu-grid-size 1 --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv --table t.e=%S/Inputs/join-right-empty.csv \
// RUN:   --whole-build-side t.r=rows,null-key-rows --whole-build-side t.e=rows \
// RUN:   | FileCheck %S/mark-join-whole-build-side.mlir
// RUN: meld-run %S/mark-join-whole-build-side.mlir --target gpu --build-joins-first \
// RUN:   --gpu-block-size 1 --gpu-grid-size 1 --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv --table t.e=%S/Inputs/join-right-empty.csv \
// RUN:   --whole-build-side t.r=rows,null-key-rows --whole-build-side t.e=rows \
// RUN:   | FileCheck %S/mark-join-whole-build-side.mlir

// A left join's rows counted by the left's key, each side read on the card
// in chunks of a row, and by many lanes.
// RUN: meld-run %S/left-join-count.mlir --target gpu --device-inputs --chunk-rows 1 \
// RUN:   --table t.l=%S/Inputs/join-left.csv --table t.r=%S/Inputs/join-right.csv \
// RUN:   | FileCheck %S/left-join-count.mlir
// RUN: meld-run %S/left-join-count.mlir --target gpu --gpu-block-size 64 --gpu-grid-size 16 \
// RUN:   --table t.l=%S/Inputs/join-left.csv --table t.r=%S/Inputs/join-right.csv \
// RUN:   | FileCheck %S/left-join-count.mlir

// Grouping what joins answer against a right side of no rows.
// RUN: meld-run %S/join-empty-right-grouped.mlir --target gpu --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.e=%S/Inputs/join-right-empty.csv | FileCheck %S/join-empty-right-grouped.mlir
// RUN: meld-run %S/join-empty-right-grouped.mlir --target gpu --device-inputs \
// RUN:   --table t.l=%S/Inputs/join-left.csv --table t.e=%S/Inputs/join-right-empty.csv \
// RUN:   | FileCheck %S/join-empty-right-grouped.mlir

// Many lanes claim rows in no order, so what is checked is the count of
// values: twenty for the left join's five rows of four fields, two each
// for semi and anti, four each for the marks.
// RUN: meld-run %S/join-kinds.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 16 --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.rn=%S/Inputs/join-right-null.csv \
// RUN:   | grep -c '^      [0-9a-z]' | FileCheck %s

// CHECK: 32
