-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Meld has the inner join and no other. An outer join answers with rows
-- no pairing of the two tables holds — an order with no customer, padded
-- out with NULLs — so it is not a pairing with a condition over it and
-- cannot be read as one. What matters is that it is turned down by name
-- rather than planned into the inner join it is not.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: not meld-sql %s --table orders=%inputs/orders.csv \
-- RUN:   --table customer=%inputs/customer.csv 2>&1 | FileCheck %s

-- CHECK: a join of type 'JOIN_TYPE_LEFT', and Meld has only the inner join

SELECT o.o_orderkey, c.c_acctbal
FROM orders o LEFT JOIN customer c ON o.o_custkey = c.c_custkey
