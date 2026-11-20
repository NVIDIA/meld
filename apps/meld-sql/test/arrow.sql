-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Arrow in and Arrow out, in one piece: the first query writes its result
-- as Arrow IPC and the second reads that file as a table, so the columns
-- the second query binds are the ones the first one named and at the types
-- it produced them.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql --table lineitem=%inputs/lineitem.csv -o %t.arrow \
-- RUN:   -c "SELECT l_quantity AS q FROM lineitem WHERE l_quantity < 24"
-- RUN: meld-sql %s --table light=%t.arrow | FileCheck %s

-- 17 + 8 + 13 + 5 + 2, over the five rows the first query kept.
-- CHECK: total: double
-- CHECK: rows: int64
-- CHECK: total:
-- CHECK: 45
-- CHECK: rows:
-- CHECK: 5

SELECT sum(q) AS total, count(*) AS rows
FROM light
