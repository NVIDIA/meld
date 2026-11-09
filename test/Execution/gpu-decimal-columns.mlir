// REQUIRES: cuda
//
// Decimal columns read and written on the GPU, the 128-bit literal among
// them. Lanes write their rows in no set order, so the rows are checked as
// a set.
//
// RUN: meld-run %S/decimal-columns.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s

// CHECK: price: decimal64(15, 2)
// CHECK: discount: decimal64(15, 2)
// CHECK: wide: decimal128(38, 2)
// CHECK-DAG: 17954.55
// CHECK-DAG: 45983.16
// CHECK-DAG: 6829.05
// CHECK-DAG: 2618.42
// CHECK-DAG: null
// CHECK-DAG: -123456789012345678901234567890.12
