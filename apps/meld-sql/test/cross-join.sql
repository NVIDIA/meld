-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Two tables in the FROM clause and nothing relating them, which DuckDB
-- plans as Substrait's `CrossRel` and Meld reads as `meld.cross_join`
-- with no filter over it at all.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table orders=%inputs/orders.csv \
-- RUN:   --table customer=%inputs/customer.csv | FileCheck %s

-- Five orders against three customers: every pairing, fifteen rows. The
-- ORDER BY is what makes them readable and nothing more — the pairing is
-- a set, and which of the two tables the runtime walks on the outside is
-- not the query's to say.

-- CHECK: o_orderkey: int64
-- CHECK: c_custkey: int64

-- CHECK:      o_orderkey:
-- CHECK:      1,
-- CHECK-NEXT: 1,
-- CHECK-NEXT: 1,
-- CHECK-NEXT: 2,
-- CHECK-NEXT: 2,
-- CHECK-NEXT: 2,
-- CHECK-NEXT: 3,
-- CHECK-NEXT: 3,
-- CHECK-NEXT: 3,
-- CHECK-NEXT: 4,
-- CHECK-NEXT: 4,
-- CHECK-NEXT: 4,
-- CHECK-NEXT: 5,
-- CHECK-NEXT: 5,
-- CHECK-NEXT: 5

-- CHECK:      c_custkey:
-- CHECK:      1,
-- CHECK-NEXT: 2,
-- CHECK-NEXT: 3,
-- CHECK-NEXT: 1,
-- CHECK-NEXT: 2,
-- CHECK-NEXT: 3,
-- CHECK-NEXT: 1,
-- CHECK-NEXT: 2,
-- CHECK-NEXT: 3,
-- CHECK-NEXT: 1,
-- CHECK-NEXT: 2,
-- CHECK-NEXT: 3,
-- CHECK-NEXT: 1,
-- CHECK-NEXT: 2,
-- CHECK-NEXT: 3

SELECT o.o_orderkey, c.c_custkey
FROM orders o, customer c
ORDER BY o.o_orderkey, c.c_custkey
