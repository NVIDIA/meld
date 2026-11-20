-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- TPC-H Q6 in full, which is `tpch-q6.sql` with the date range it leaves
-- out. The range turns no row away that the discount and the quantity do
-- not turn away already, so the same number comes out: what it shows is
-- that a date constant now reaches the plan, and means the day it says.
--
-- A planner writes `DATE '1994-01-01'` as the text of the date and a cast
-- of it to `date`, so the cast is where the text is read as the value.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table lineitem=%inputs/lineitem.csv \
-- RUN:   | FileCheck %s
-- RUN: meld-sql %s --table lineitem=%inputs/lineitem.csv \
-- RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
--
-- And the plan printed is a plan Meld takes, run to the same answer.
--
-- RUN: meld-sql %s --table lineitem=%inputs/lineitem.csv --emit-mlir \
-- RUN:   > %t.mlir
-- RUN: meld-run %t.mlir --table lineitem=%inputs/lineitem.csv \
-- RUN:   | FileCheck %s

-- The date is written as the date, not as the count of days it is held as.
-- RUN: meld-sql %s --table lineitem=%inputs/lineitem.csv --emit-mlir \
-- RUN:   | FileCheck %s --check-prefix=MLIR
-- MLIR: meld.literal #meld.date<"1994-01-01">
-- MLIR: meld.literal #meld.date<"1995-01-01">

-- 17954.55 * 0.06 + 10210.96 * 0.05 + 2618.42 * 0.05
-- CHECK: revenue: double
-- CHECK: 1718.742

SELECT sum(l_extendedprice * l_discount) AS revenue
FROM lineitem
WHERE l_shipdate >= DATE '1994-01-01'
  AND l_shipdate < DATE '1995-01-01'
  AND l_discount BETWEEN 0.05 AND 0.07
  AND l_quantity < 24
