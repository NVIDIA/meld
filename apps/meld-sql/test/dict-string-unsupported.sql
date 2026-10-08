-- What a column of codes cannot be asked for yet. Each is refused rather
-- than answered with the codes, which is the whole of what matters about
-- them: a query that is not run is one to come back to, and a column of
-- integers printed where the strings were asked for is not.
--
-- REQUIRES: duckdb-substrait
--
-- RUN: meld-store --dictionary-encode %inputs/lineitem-flags.csv \
-- RUN:   --column l_returnflag=returnflag --column l_linestatus=linestatus \
-- RUN:   -o %t.arrow

-- Codes stand for their strings and are not ordered as they are, so a
-- comparison between two of them answers only whether they are the same.
-- RUN: not meld-sql --table returns=%t.arrow 2>&1 \
-- RUN:   -c "SELECT count(*) FROM returns WHERE l_returnflag > 'A'" \
-- RUN:   | FileCheck %s --check-prefix=COMPARE
-- COMPARE: no lowering for 'gt' over dictionary codes: only equality within one domain

-- Two columns of different domains are two sets of codes, and the same
-- code in each stands for a different string.
-- RUN: not meld-sql --table returns=%t.arrow 2>&1 \
-- RUN:   -c "SELECT count(*) FROM returns WHERE l_returnflag = l_linestatus" \
-- RUN:   | FileCheck %s --check-prefix=DOMAINS
-- DOMAINS: no lowering for 'equal' over dictionary codes: only equality within one domain

-- A string away from a column of codes is a string of no domain, and the
-- only string Meld has is one of a domain.
-- RUN: not meld-sql --table returns=%t.arrow 2>&1 \
-- RUN:   -c "SELECT CASE WHEN l_quantity > 5 THEN 'A' ELSE 'B' END FROM returns" \
-- RUN:   | FileCheck %s --check-prefix=ALONE
-- ALONE: a string outside a comparison with a column of codes

-- RUN: not meld-sql %s --table returns=%t.arrow 2>&1 \
-- RUN:   | FileCheck %s --check-prefix=ORDER
-- ORDER: ordering by dictionary-encoded field 0 not supported yet

SELECT l_returnflag FROM returns ORDER BY l_returnflag
