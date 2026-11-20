-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Sorting on two keys in opposite directions, then skipping a row and
-- keeping a few. The file is unsorted on both, so an answer in this order
-- is one the query produced and not one the file handed over.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-sql %s --table returns=%inputs/lineitem-returns.csv \
-- RUN:   | FileCheck %s
-- RUN: meld-sql %s --table returns=%inputs/lineitem-returns.csv \
-- RUN:   --chunk-rows 1 --jobs 8 | FileCheck %s

-- Flag 0 holds 10, 20, 7, 1, 4; the heaviest is dropped by the offset and
-- the lightest by the limit.
-- CHECK: l_returnflag: int64
-- CHECK: l_quantity: double

-- CHECK: l_returnflag:
-- CHECK: 0,
-- CHECK: 0,
-- CHECK: 0

-- CHECK: l_quantity:
-- CHECK: 10,
-- CHECK: 7,
-- CHECK: 4

SELECT l_returnflag, l_quantity
FROM returns
ORDER BY l_returnflag ASC, l_quantity DESC
LIMIT 3 OFFSET 1
