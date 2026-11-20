-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- A query that reads no column of the table it selects from. DuckDB numbers
-- the fields of the project as though the scan beneath it produced nothing,
-- and then writes a scan of the whole table, so the one number in the emit
-- picks the table's second column instead of the computed value. The plan
-- is well formed and means something — it would answer with l_linestatus —
-- so the only place to catch it is the project, whose emit drops the value
-- it just computed.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: not meld-sql %s --table returns=%inputs/lineitem-returns.csv 2>&1 \
-- RUN:   | FileCheck %s

-- CHECK: a project whose emit drops a value it computes

SELECT 1 + 1 AS two
FROM returns
