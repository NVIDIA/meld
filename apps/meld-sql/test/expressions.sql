-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Expressions in a projection: a CASE, which arrives as `meld.if_then`, and
-- a boolean built out of comparisons. Two rows of the file are missing a
-- value, so the answer is also a statement about three-valued logic: the
-- row with no quantity has a flag of neither true nor false, because one
-- side of the `OR` is false and the other is unknown.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table lineitem=%inputs/lineitem.csv | FileCheck %s

-- CHECK: big: double
-- CHECK: flag: bool

-- The three rows discounted above 0.06 keep their price; the rest, and the
-- row with no discount at all, fall to the else.
-- CHECK: big:
-- CHECK: 0,
-- CHECK: 45983.16,
-- CHECK: 0,
-- CHECK: 39620.34,
-- CHECK: 0,
-- CHECK: 0,
-- CHECK: 0,
-- CHECK: 0,
-- CHECK: 52481.37,
-- CHECK: 0

-- CHECK: flag:
-- CHECK: true,
-- CHECK: true,
-- CHECK: true,
-- CHECK: true,
-- CHECK: true,
-- CHECK: null,
-- CHECK: true,
-- CHECK: true,
-- CHECK: true,
-- CHECK: false

SELECT CASE WHEN l_discount > 0.06 THEN l_extendedprice ELSE 0.0 END AS big,
       (l_quantity >= 17 AND l_discount <> 0.06) OR NOT (l_quantity = 2) AS flag
FROM lineitem
