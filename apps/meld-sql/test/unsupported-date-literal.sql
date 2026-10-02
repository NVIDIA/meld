-- The date range TPC-H Q6 has and `tpch-q6.sql` does not. The column is
-- read as a date, so the comparison is well typed and the plan is one
-- Substrait states; what stops it is that `meld.literal` carries a builtin
-- attribute and a date is not one, so there is no way to write the constant
-- down. Approximating it as the integer a date is stored as would compare
-- against the column and quietly mean another day, so the query is turned
-- down instead.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: not meld-sql %s --table lineitem=%inputs/lineitem.csv 2>&1 \
-- RUN:   | FileCheck %s

-- The text of the date is in the message, because a string literal is also
-- what a plan holds for other reasons and the kind alone would not say
-- which part of the query to go and look at.
-- CHECK: Meld has no string literal, and the plan has one of '1994-01-01'
-- CHECK-SAME: date or a timestamp

SELECT sum(l_extendedprice * l_discount) AS revenue
FROM lineitem
WHERE l_shipdate >= DATE '1994-01-01'
  AND l_shipdate < DATE '1995-01-01'
