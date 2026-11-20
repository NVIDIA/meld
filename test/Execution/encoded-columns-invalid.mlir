// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// What --encode turns away, over date-filter.mlir and hash-join.mlir.

// RUN: not meld-run %S/date-filter.mlir --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --encode l_shipdate 2>&1 | FileCheck %s --check-prefix=SYNTAX
// SYNTAX: meld-run: expected --encode <table>.<column>=<scheme>, got 'l_shipdate'

// RUN: not meld-run %S/date-filter.mlir --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_shipdate=@nope 2>&1 | FileCheck %s --check-prefix=NO-SCHEME
// NO-SCHEME: meld-run: no codec.scheme @nope in --codec-schemes

// RUN: not meld-run %S/date-filter.mlir --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_discount=date 2>&1 | FileCheck %s --check-prefix=COLUMN
// COLUMN: meld-run: --encode names column 'l_discount' of table 'tpch.lineitem', which the plan does not read

// RUN: not meld-run %S/date-filter.mlir --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.orders.o_orderkey=key 2>&1 | FileCheck %s --check-prefix=TABLE
// TABLE: meld-run: --encode names table 'tpch.orders', which the plan does not read

// RUN: not meld-run %S/date-filter.mlir --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_shipdate=key 2>&1 | FileCheck %s --check-prefix=WIDTH
// WIDTH: meld-run: could not encode 'l_shipdate' of table 'tpch.lineitem': scheme @key encodes i64, not date32[day]

// RUN: not meld-run %S/date-filter.mlir --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_extendedprice=signed 2>&1 | FileCheck %s --check-prefix=FLOAT
// FLOAT: meld-run: could not encode 'l_extendedprice' of table 'tpch.lineitem': scheme @signed encodes i32, not double

// RUN: not meld-run %S/date-filter.mlir --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_shipdate=flag 2>&1 | FileCheck %s --check-prefix=NARROW
// NARROW: meld-run: could not encode 'l_shipdate' of table 'tpch.lineitem': scheme @flag of i8 cannot store 8839, at row 0

// A join's table is built on the host, which reads no encoded key yet.
// RUN: not meld-run %S/hash-join.mlir --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.orderlines.l_orderkey=key 2>&1 | FileCheck %s --check-prefix=BUILD
// BUILD: error: could not build a join's table: no pairing on an encoded column on the build side yet
