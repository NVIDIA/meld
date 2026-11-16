// REQUIRES: cuda
//
// The kinds of meld.join on the GPU. One lane runs the left's rows in
// order, so its answers are the CPU's, row for row.
// RUN: meld-run %S/join-kinds.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.rn=%S/Inputs/join-right-null.csv | FileCheck %S/join-kinds.mlir

// Many lanes claim rows in no order, so what is checked is the count of
// values: twenty for the left join's five rows of four fields, two each
// for semi and anti, four each for the marks.
// RUN: meld-run %S/join-kinds.mlir --target gpu --gpu-block-size 64 \
// RUN:   --gpu-grid-size 16 --table t.l=%S/Inputs/join-left.csv \
// RUN:   --table t.r=%S/Inputs/join-right.csv \
// RUN:   --table t.rn=%S/Inputs/join-right-null.csv \
// RUN:   | grep -c '^      [0-9a-z]' | FileCheck %s

// CHECK: 32
