// REQUIRES: cuda
//
// Strings on the GPU: their offsets and bytes copied to the card and
// compared there, a fragment's offsets starting at its first row.
//
// RUN: meld-run %S/varchar-filter.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv | FileCheck %s
// RUN: meld-run %S/varchar-filter.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv | FileCheck %s

// CHECK: ----
// CHECK: keys:
// CHECK: 22
// CHECK: rows:
// CHECK: 5
