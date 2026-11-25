// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Plans written for plain columns, run over encoded ones of a few rows to a
// chunk, so that small inputs span several chunks and fragments start in
// the middle of a column. Each answer is the one the plan checks plain.

// Grouping keys of i8, and a signed measure.
// RUN: meld-run %S/group-by-extremes.mlir \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_returnflag=flag \
// RUN:   --encode tpch.lineitem.l_linestatus=flag \
// RUN:   --encode tpch.lineitem.l_partkey=signed | FileCheck %S/group-by-extremes.mlir
// RUN: meld-run %S/group-by-extremes.mlir --chunk-rows 1 --jobs 4 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_returnflag=flag \
// RUN:   --encode tpch.lineitem.l_linestatus=flag \
// RUN:   --encode tpch.lineitem.l_partkey=signed | FileCheck %S/group-by-extremes.mlir

// A date, in fragments of a chunk.
// RUN: meld-run %S/date-filter.mlir --chunk-rows 1 --jobs 4 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_shipdate=date | FileCheck %S/date-filter.mlir

// The same date stored as an i16, and doubles as the i64s that hold their
// bits.
// RUN: meld-run %S/date-filter.mlir --chunk-rows 1 --jobs 4 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_shipdate=narrowdate | FileCheck %S/date-filter.mlir
// RUN: meld-run %S/tpch-q6.mlir --chunk-rows 3 --jobs 4 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=key \
// RUN:   --encode tpch.lineitem.l_extendedprice=key \
// RUN:   --encode tpch.lineitem.l_discount=key | FileCheck %S/tpch-q6.mlir

// Decimals, as the integers that hold their unscaled values: of 64 bits with
// a NULL among them and of 32 with one, each at its own width, and one of 64
// bits stored as an i32 it is sign-extended from.
// RUN: meld-run %S/decimal-aggregate.mlir --chunk-rows 3 --jobs 4 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_extendedprice=key \
// RUN:   --encode tpch.lineitem.l_discount=key | FileCheck %S/decimal-aggregate.mlir
// RUN: meld-run %S/decimal-columns.mlir --chunk-rows 3 --jobs 4 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_extendedprice=signed \
// RUN:   --encode tpch.lineitem.l_quantity=signed | FileCheck %S/decimal-columns.mlir

// A join's probe side, whose deltas are stored a value per row.
// RUN: meld-run %S/hash-join.mlir --chunk-rows 2 --jobs 1 \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.orders.o_orderkey=key | FileCheck %S/hash-join.mlir

// A nullable column in fragments of two rows, so that most of them start
// partway into a byte of its validity.
// RUN: %python %S/Inputs/lineitem-integers.py 100 > %t.csv
// RUN: meld-run %S/encoded-tpch-q6.mlir --table tpch.lineitem=%t.csv > %t.plain
// RUN: meld-run %S/encoded-tpch-q6.mlir --chunk-rows 2 --jobs 4 \
// RUN:   --table tpch.lineitem=%t.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=signed > %t.encoded
// RUN: diff %t.plain %t.encoded

// And stored as an i8.
// RUN: meld-run %S/encoded-tpch-q6.mlir --chunk-rows 4 --jobs 4 \
// RUN:   --table tpch.lineitem=%t.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=flag > %t.narrow
// RUN: diff %t.plain %t.narrow
