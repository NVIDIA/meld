-- What a column of codes cannot be asked for yet. Both are refused rather
-- than answered with the codes, which is the whole of what matters about
-- them: a query that is not run is one to come back to, and a column of
-- integers printed where the strings were asked for is not.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-store --dictionary-encode %inputs/lineitem-flags.csv \
-- RUN:   --column l_returnflag=returnflag --column l_linestatus=linestatus \
-- RUN:   -o %t.arrow

-- A string compared against the column has to be looked up in the domain
-- before the comparison can be one between codes.
-- RUN: not meld-sql --table returns=%t.arrow 2>&1 \
-- RUN:   -c "SELECT count(*) FROM returns WHERE l_returnflag = 'A'" \
-- RUN:   | FileCheck %s --check-prefix=LITERAL
-- LITERAL: Meld has no type for Substrait's 'string'

-- RUN: not meld-sql %s --table returns=%t.arrow 2>&1 \
-- RUN:   | FileCheck %s --check-prefix=ORDER
-- ORDER: ordering by dictionary-encoded field 0 not supported yet

SELECT l_returnflag FROM returns ORDER BY l_returnflag
