-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- An inner join, which DuckDB plans as Substrait's `JoinRel` and Meld
-- reads as a pairing with a filter over it. The condition is nothing the
-- join carries: it is the `meld.filter` the dialect already had, reading
-- a row of both sides at once.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table orders=%inputs/orders.csv \
-- RUN:   --table customer=%inputs/customer.csv | FileCheck %s
-- RUN: meld-sql %s --table orders=%inputs/orders.csv \
-- RUN:   --table customer=%inputs/customer.csv --chunk-rows 2 --jobs 4 \
-- RUN:   | FileCheck %s

-- Every order names a customer and no two customers share a key, so the
-- fifteen pairings come down to one row per order. The balances say the
-- pairing was done and not guessed at: the order of customer 2 is beside
-- 22, which is nowhere near it in either file.

-- CHECK: o_orderkey: int64
-- CHECK: c_acctbal: double

-- CHECK: o_orderkey:
-- CHECK: 1,
-- CHECK: 2,
-- CHECK: 3,
-- CHECK: 4,
-- CHECK: 5

-- CHECK: c_acctbal:
-- CHECK: 22,
-- CHECK: 11,
-- CHECK: 22,
-- CHECK: 33,
-- CHECK: 11

SELECT o.o_orderkey, c.c_acctbal
FROM orders o JOIN customer c ON o.o_custkey = c.c_custkey
ORDER BY o.o_orderkey
