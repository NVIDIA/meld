-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- SELECT DISTINCT, which is a grouping on every column and no aggregate.
-- The grouping is written as a reference to an expression DuckDB lists
-- beside the relation rather than inline, and the reference says which
-- field of the row it is without saying which row — there being only one it
-- could be.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table returns=%inputs/lineitem-returns.csv \
-- RUN:   | FileCheck %s
-- RUN: meld-sql %s --table returns=%inputs/lineitem-returns.csv \
-- RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s

-- The file holds four of the four pairs.
-- CHECK: l_returnflag: int64
-- CHECK: l_linestatus: int64

-- CHECK: l_returnflag:
-- CHECK: 0,
-- CHECK: 0,
-- CHECK: 1,
-- CHECK: 1

-- CHECK: l_linestatus:
-- CHECK: 0,
-- CHECK: 1,
-- CHECK: 0,
-- CHECK: 1

SELECT DISTINCT l_returnflag, l_linestatus
FROM returns
ORDER BY l_returnflag, l_linestatus
