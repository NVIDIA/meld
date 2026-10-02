-- Meld has no join, so neither has this. What matters is that the query is
-- turned down by name rather than planned into something else.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: not meld-sql %s --table lineitem=%inputs/lineitem.csv \
-- RUN:   --table returns=%inputs/lineitem-returns.csv 2>&1 | FileCheck %s

-- CHECK: Meld has no relation for Substrait's 'cross'

SELECT lineitem.l_quantity, returns.l_returnflag
FROM lineitem, returns
