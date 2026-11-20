-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Grouping on two keys, with one of each aggregate Meld lowers. The file
-- holds a missing quantity in the group keyed (1, 0), which is where `sum`
-- and `count(*)` have to disagree: one skips the row and the other counts
-- it.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table returns=%inputs/lineitem-returns.csv \
-- RUN:   | FileCheck %s
-- RUN: meld-sql %s --table returns=%inputs/lineitem-returns.csv \
-- RUN:   --chunk-rows 2 --jobs 4 | FileCheck %s

-- CHECK: l_returnflag: int64
-- CHECK: l_linestatus: int64
-- CHECK: qty: double
-- CHECK: tally: int64
-- CHECK: price: double
-- CHECK: lightest: double
-- CHECK: heaviest: double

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

-- 10 + 20 + 1, 7 + 4, 5 + 2 with one missing, 3 + 6
-- CHECK: qty:
-- CHECK: 31,
-- CHECK: 11,
-- CHECK: 7,
-- CHECK: 9

-- The third group has three rows and a sum of two of them.
-- CHECK: tally:
-- CHECK: 3,
-- CHECK: 2,
-- CHECK: 3,
-- CHECK: 2

-- CHECK: price:
-- CHECK: 101.66666666666667,
-- CHECK: 55,
-- CHECK: 33.333333333333336,
-- CHECK: 35

-- CHECK: lightest:
-- CHECK: 1,
-- CHECK: 4,
-- CHECK: 2,
-- CHECK: 3

-- CHECK: heaviest:
-- CHECK: 20,
-- CHECK: 7,
-- CHECK: 5,
-- CHECK: 6

SELECT l_returnflag,
       l_linestatus,
       sum(l_quantity) AS qty,
       count(*) AS tally,
       avg(l_extendedprice) AS price,
       min(l_quantity) AS lightest,
       max(l_quantity) AS heaviest
FROM returns
GROUP BY l_returnflag, l_linestatus
ORDER BY l_returnflag, l_linestatus
