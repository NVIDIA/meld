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

// An average is where a lane's keeping running totals of its own is the
// whole point. A lane cannot answer with an average — it has seen the
// rows it has seen and nothing tells it how that compares with the rest —
// so what it leaves is a sum and a count, which is also all a CPU chunk
// leaves, and one division answers for every lane of the launch at once.
// A grid of one lane and a grid of hundreds divide the same two numbers.
//
// RUN: meld-run %S/average.mlir --target gpu \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=MEAN
// RUN: meld-run %S/average.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s --check-prefix=MEAN
// RUN: meld-run %S/average.mlir --target gpu --chunk-rows 2 \
// RUN:   --table t=%S/Inputs/lineitem.csv | FileCheck %s --check-prefix=MEAN

// MEAN: rows:
// MEAN: 9
// MEAN: mean:
// MEAN: 19.333333333333332
// MEAN: total:
// MEAN: 174
// MEAN: mean_price:
// MEAN: 23591.308

// The same, over values whose sums do not fit the type the averages
// answer in. A lane folds into the wider column the sum needs, so what
// reaches the card is the widening already done and nothing it has to
// know about.
//
// RUN: meld-run %S/average-narrow.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s --check-prefix=NARROW
// RUN: meld-run %S/average-narrow.mlir --target gpu --chunk-rows 2 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s --check-prefix=NARROW

// NARROW: mean_partkey:
// NARROW: 1800000000
// NARROW: mean_discount:
// NARROW: 2.3999999e+38
