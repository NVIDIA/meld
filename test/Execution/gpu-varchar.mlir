// REQUIRES: cuda
//
// Strings on the GPU: their offsets and bytes copied to the card and
// compared there, a fragment's offsets starting at its first row, and
// string literals read out of the buffer the card is handed.
//
// RUN: meld-run %S/varchar-filter.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv | FileCheck %s --check-prefix=FILTER
// RUN: meld-run %S/varchar-filter.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv | FileCheck %s --check-prefix=FILTER
// RUN: meld-run %S/varchar-literal.mlir --target gpu --chunk-rows 3 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-shipmodes.csv | FileCheck %s --check-prefix=LITERAL

// FILTER: ----
// FILTER: keys:
// FILTER: 22
// FILTER: rows:
// FILTER: 5

// LITERAL: ----
// LITERAL: listed:
// LITERAL: 11
// LITERAL: in_range:
// LITERAL: 10
