// REQUIRES: cudf
//
// The aggregates through cuDF's reductions. A count is not one of them:
// cuDF already knows how many rows a column has and how many are null, so
// counting is subtraction rather than a pass over the data.
//
// RUN: meld-run %S/aggregate.mlir --target cudf \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s

// CHECK-DAG: rows: int64 not null
// CHECK-DAG: total: double
// CHECK-DAG: smallest: double
// CHECK-DAG: largest: double

// CHECK: rows:
// CHECK: 9
// CHECK: total:
// CHECK: 174
// CHECK: smallest:
// CHECK: 2
// CHECK: largest:
// CHECK: 41

// A root asking for the measures in an order of its own costs cuDF
// nothing either: the reductions answer in the order they are written in
// and the answer is read off those columns, so the choice is which
// column view goes where.
//
// RUN: meld-run %S/aggregate-chosen.mlir --target cudf \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=CHOSEN

// CHOSEN: total:
// CHOSEN: 174
// CHOSEN: rows:
// CHOSEN: 9
// CHOSEN: total_again:
// CHOSEN: 174

// A reduction over nothing answers with a scalar that is not valid, which
// is the NULL a sum of no rows should be; a count of no rows is still a
// number, and it is zero.
//
// RUN: meld-run %S/aggregate-no-rows.mlir --target cudf \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=EMPTY

// EMPTY: rows:
// EMPTY: 0
// EMPTY: total:
// EMPTY: null
