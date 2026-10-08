-- Grouping on a column stored as codes. The file says which domain they
-- came from, so the planner is told the column is text and plans the query
-- over strings, while what Meld reads and groups is the integers. The
-- strings come back at the end, which is the only place in the query they
-- are needed.
--
-- The groups are ordered by their sum because ordering by the flag itself
-- is not supported yet.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-store --dictionary-encode %inputs/lineitem-flags.csv \
-- RUN:   --column l_returnflag=returnflag --column l_linestatus=linestatus \
-- RUN:   -o %t.arrow
-- RUN: meld-sql %s --table returns=%t.arrow | FileCheck %s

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
