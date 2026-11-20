-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- A FILTER on an aggregate, which DuckDB's Substrait producer leaves out of
-- the plan rather than refusing to write one. The plan that comes back is a
-- valid plan for a different query — the aggregate over every row — so
-- nothing downstream has anything to object to, and the answer would be 58
-- where it should be 43. So the query is read before it is planned, and
-- turned down for a clause that would not reach the plan.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: not meld-sql %s --table returns=%inputs/lineitem-returns.csv 2>&1 \
-- RUN:   | FileCheck %s

-- CHECK: leaves a FILTER clause out of the plan
-- CHECK-SAME: sum(CASE WHEN <condition> THEN <value> END)

SELECT sum(l_quantity) FILTER (WHERE l_quantity > 5) AS big
FROM returns
