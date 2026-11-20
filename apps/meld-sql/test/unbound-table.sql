-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- A table the query reads and no `--table` binds. There is nothing to read
-- the columns of, so DuckDB never hears of the table and the query fails to
-- bind, which is the error a reader of the query would expect.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: not meld-sql %s 2>&1 | FileCheck %s
--
-- Binding a different table does not help, since the name still is not one.
--
-- RUN: not meld-sql %s --table returns=%inputs/lineitem-returns.csv 2>&1 \
-- RUN:   | FileCheck %s

-- CHECK: Table with name nosuch does not exist

SELECT l_quantity FROM nosuch
