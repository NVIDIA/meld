// REQUIRES: cuda
//
// The aggregates on the GPU, over the plans the CPU runs. Every lane keeps
// running totals of its own and leaves them as a row, so the runtime folds
// far more partial rows here than it does for a CPU run, which leaves one
// per chunk. The answers are the same either way.
//
// RUN: meld-run %S/aggregate.mlir --target gpu \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %S/aggregate.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: meld-run %S/aggregate.mlir --target gpu --chunk-rows 2 \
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

// Nothing counted is still an answer: a count of nothing is zero, a sum of
// nothing is NULL. On a GPU a lane with no rows writes no partial at all,
// so this is what the runtime makes of having been given none.
//
// RUN: meld-run %S/aggregate-no-rows.mlir --target gpu \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=EMPTY
// RUN: meld-run %S/aggregate-no-rows.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 4 --table t=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=EMPTY

// EMPTY: rows:
// EMPTY: 0
// EMPTY: total:
// EMPTY: null
