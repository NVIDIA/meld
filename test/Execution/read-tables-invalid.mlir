// RUN: not meld-run %s 2>&1 | FileCheck %s --check-prefix=UNBOUND
// RUN: not meld-run %s --table t=%S/Inputs/nulls-where-promised-none.csv \
// RUN:   2>&1 | FileCheck %s --check-prefix=NULLS
// RUN: not meld-run %s --table t=%S/Inputs/lineitem.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRONG-FILE

// UNBOUND: no file bound to table 't'; pass --table t=<path>

// The plan reads `a` as a type with no NULLs, and the file has one. The
// message says what was read rather than where it came from, because the
// same reading is done again for each root when it runs, over a table the
// caller may have bound rather than any file; the driver's own message
// names the file.
// NULLS: could not read table 't' from
// NULLS-SAME: the plan reads column 'a' as a type with no NULLs, and it has 1 of them

// A table may hold more columns than the plan reads, and in another order,
// but not fewer.
// WRONG-FILE: the plan reads a column 'a' the table does not have

meld.plan version "0.99.0" {
  meld.root names ["a", "b"] {
    %t = meld.named_table ["t"] columns ["a", "b"] : !meld.relation<i64, i64>
    meld.yield %t : !meld.relation<i64, i64>
  }
}
