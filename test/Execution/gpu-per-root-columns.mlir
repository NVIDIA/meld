// REQUIRES: cuda
//
// The roots of per-root-columns.mlir on a card, where a unit reaches its
// columns through a table of pointers built per launch. Each root is given
// the columns it was compiled to read, in its own order, out of the one
// table bound for all of them.
// RUN: meld-run %S/per-root-columns.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %S/per-root-columns.mlir

// And cut into fragments, where a root reaches its columns a fragment at a
// time.
// RUN: meld-run %S/per-root-columns.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %S/per-root-columns.mlir
