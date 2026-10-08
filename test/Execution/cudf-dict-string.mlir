// REQUIRES: cudf
//
// Codes through cuDF's kernels, which compare them as the integers they
// are, like every other backend: the encoding is nothing cuDF is told
// about. What it answers with is codes, and the strings they stand for are
// read off afterwards, the same dictionary and the same strings.
//
// RUN: meld-run %S/filter-dict-string.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict | FileCheck %s

// CHECK: flag: string not null

// CHECK:      flag:
// CHECK:      "A",
// CHECK-NEXT: "A",
// CHECK-NEXT: "N",
// CHECK-NEXT: "A",
// CHECK-NEXT: "N"
