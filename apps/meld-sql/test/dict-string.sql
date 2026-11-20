-- Part of Meld, under the Apache License v2.0.
-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Grouping on a column stored as codes. The file says which domain they
-- came from, so the planner is told the column is text and plans the query
-- over strings, while what Meld reads and groups is the integers. The
-- strings come back at the end, which is the only place in the query they
-- are needed.
--
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-store --dictionary-encode %inputs/lineitem-flags.csv \
-- RUN:   --column l_returnflag=returnflag --column l_linestatus=linestatus \
-- RUN:   -o %t.arrow
-- RUN: meld-sql %s --table returns=%t.arrow | FileCheck %s

-- A string the query compares the column against is nowhere in the file:
-- what is there is the code standing for it, and which code that is
-- depends on the dictionary the domain is served by. So the plan keeps the
-- string, and binding it to data is where it becomes a code.
--
-- RUN: meld-sql --table returns=%t.arrow --emit-mlir \
-- RUN:   -c "SELECT count(*) FROM returns WHERE l_returnflag = 'A'" \
-- RUN:   | FileCheck %s --check-prefix=PLAN
-- PLAN: meld.literal #meld.string<"A">

-- RUN: meld-sql --table returns=%t.arrow \
-- RUN:   -c "SELECT count(*) FROM returns WHERE l_returnflag = 'A'" \
-- RUN:   | FileCheck %s --check-prefix=FILTER
-- FILTER: count_star(): int64
-- FILTER: 5

-- One the dictionary does not hold is a string no row can be compared
-- equal to, rather than one the query cannot ask about.
--
-- RUN: meld-sql --table returns=%t.arrow \
-- RUN:   -c "SELECT count(*) FROM returns WHERE l_returnflag = 'Z'" \
-- RUN:   | FileCheck %s --check-prefix=ABSENT
-- ABSENT: count_star(): int64
-- ABSENT: 0

-- The groups put in order of the flag, which is in order of the strings:
-- the answer is decoded before it is ordered, so what Arrow compares is
-- the text and not the codes.
--
-- RUN: meld-sql --table returns=%t.arrow \
-- RUN:   -c "SELECT l_returnflag, count(*) AS tally FROM returns \
-- RUN:        GROUP BY l_returnflag ORDER BY l_returnflag DESC" \
-- RUN:   | FileCheck %s --check-prefix=ORDER
-- ORDER: l_returnflag: string
-- ORDER:      l_returnflag:
-- ORDER:      "N",
-- ORDER-NEXT: "A"

-- CHECK: l_returnflag: string
-- CHECK: qty: double
-- CHECK: tally: int64

-- CHECK: l_returnflag:
-- CHECK: "N",
-- CHECK: "A"

-- 5 + 3 + 2 + 6 with one missing, and 10 + 20 + 7 + 1 + 4.
-- CHECK: qty:
-- CHECK: 16,
-- CHECK: 42

-- The row with no quantity is a row of its group all the same.
-- CHECK: tally:
-- CHECK: 5,
-- CHECK: 5

SELECT l_returnflag,
       sum(l_quantity) AS qty,
       count(*) AS tally
FROM returns
GROUP BY l_returnflag
ORDER BY qty
