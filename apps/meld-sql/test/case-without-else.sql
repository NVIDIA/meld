-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- The rewrite the FILTER error asks for, which has to produce the number
-- the FILTER would have. A CASE with no ELSE is NULL where the condition
-- does not hold, and an aggregate skips NULL, so the two mean the same
-- thing.
--
-- The NULL also has no type of its own in the plan: DuckDB writes it
-- untyped and casts it, because it was going to cast it anyway. The type is
-- taken from the cast.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table returns=%inputs/lineitem-returns.csv \
-- RUN:   | FileCheck %s
-- RUN: meld-sql %s --table returns=%inputs/lineitem-returns.csv \
-- RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
--
-- RUN: meld-sql %s --table returns=%inputs/lineitem-returns.csv --emit-mlir \
-- RUN:   | FileCheck %s --check-prefix=PLAN

-- 10 + 20 + 7 + 6, the quantities above five.
-- CHECK: big: double
-- CHECK: 43

-- PLAN: meld.if_then
-- PLAN: } then {
-- PLAN: } else {
-- PLAN: meld.null : !meld.nullable<f64>

SELECT sum(CASE WHEN l_quantity > 5 THEN l_quantity END) AS big
FROM returns
