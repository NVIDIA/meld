-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- TPC-H Q6 as a query, over the rows Meld's own `test/Execution/tpch-q6.mlir`
-- runs its hand-written plan over. The same number has to come out, however
-- the input is split, and whatever the plan looks like on the way.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table tpch.lineitem=%inputs/lineitem.csv \
-- RUN:   | FileCheck %s
-- RUN: meld-sql %s --table tpch.lineitem=%inputs/lineitem.csv \
-- RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
-- RUN: meld-sql %s --table tpch.lineitem=%inputs/lineitem.csv \
-- RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s
--
-- A query with no file named is read from standard input.
--
-- RUN: meld-sql --table tpch.lineitem=%inputs/lineitem.csv < %s \
-- RUN:   | FileCheck %s
--
-- And the plan printed is a plan Meld takes, run by Meld's own driver to
-- the same answer.
--
-- RUN: meld-sql %s --table tpch.lineitem=%inputs/lineitem.csv --emit-mlir \
-- RUN:   > %t.mlir
-- RUN: meld-run %t.mlir --table tpch.lineitem=%inputs/lineitem.csv \
-- RUN:   | FileCheck %s

-- 17954.55 * 0.06 + 10210.96 * 0.05 + 2618.42 * 0.05
-- CHECK: revenue: double
-- CHECK: 1718.742

SELECT sum(l_extendedprice * l_discount) AS revenue
FROM tpch.lineitem
WHERE l_discount BETWEEN 0.05 AND 0.07
  AND l_quantity < 24
