// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: cuda
//
// encoded-columns.mlir on the GPU.

// RUN: meld-run %S/group-by-extremes.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_returnflag=flag \
// RUN:   --encode tpch.lineitem.l_linestatus=flag \
// RUN:   --encode tpch.lineitem.l_partkey=signed | FileCheck %S/group-by-extremes.mlir

// RUN: meld-run %S/date-filter.mlir --target gpu --chunk-rows 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_shipdate=date | FileCheck %S/date-filter.mlir

// RUN: meld-run %S/date-filter.mlir --target gpu --chunk-rows 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_shipdate=narrowdate | FileCheck %S/date-filter.mlir
// RUN: meld-run %S/tpch-q6.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=key \
// RUN:   --encode tpch.lineitem.l_extendedprice=key \
// RUN:   --encode tpch.lineitem.l_discount=key | FileCheck %S/tpch-q6.mlir

// Decimals of 64 bits, as the i64s that hold their unscaled values and as
// i32s they are sign-extended from.
// RUN: meld-run %S/decimal-aggregate.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_extendedprice=key \
// RUN:   --encode tpch.lineitem.l_discount=key | FileCheck %S/decimal-aggregate.mlir
// RUN: meld-run %S/decimal-aggregate.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_extendedprice=signed \
// RUN:   --encode tpch.lineitem.l_discount=signed | FileCheck %S/decimal-aggregate.mlir

// Rows come back in no order, so this counts the pairs.
// RUN: meld-run %S/hash-join.mlir --target gpu --chunk-rows 2 \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.orders.o_orderkey=key \
// RUN:   | grep -c '^      [0-9]' | FileCheck %S/hash-join.mlir --check-prefix=PAIRS

// RUN: %python %S/Inputs/lineitem-integers.py 100 > %t.csv
// RUN: meld-run %S/encoded-tpch-q6.mlir --table tpch.lineitem=%t.csv > %t.plain
// RUN: meld-run %S/encoded-tpch-q6.mlir --target gpu --chunk-rows 2 \
// RUN:   --table tpch.lineitem=%t.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=signed > %t.encoded
// RUN: diff %t.plain %t.encoded
// RUN: meld-run %S/encoded-tpch-q6.mlir --target gpu --chunk-rows 4 \
// RUN:   --table tpch.lineitem=%t.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=flag > %t.narrow
// RUN: diff %t.plain %t.narrow
