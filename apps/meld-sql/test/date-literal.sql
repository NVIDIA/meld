-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- A date range on its own, so that the dates are what decide the answer
-- rather than riding along with a discount and a quantity that would have
-- turned the same rows away.
--
-- Both ends sit a day from a row: 1993-12-31 is just below the range and
-- 1995-01-01 is the day it stops before, so a constant off by a day, or a
-- comparison that reads the wrong way round, changes the number.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table lineitem=%inputs/lineitem.csv \
-- RUN:   | FileCheck %s
-- RUN: meld-sql %s --table lineitem=%inputs/lineitem.csv \
-- RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s

-- Every row shipped in 1994, which is every row but the two outside it.
-- The row with no discount is NULL times a price, which a sum skips.
-- CHECK: revenue: double
-- CHECK: 12185.9943

SELECT sum(l_extendedprice * l_discount) AS revenue
FROM lineitem
WHERE l_shipdate >= DATE '1994-01-01'
  AND l_shipdate < DATE '1995-01-01'
