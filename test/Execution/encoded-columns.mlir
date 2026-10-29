// Plans written for plain columns, run over encoded ones of a few rows to a
// chunk, so that small inputs span several chunks and fragments start in
// the middle of a column. Each answer is the one the plan checks plain.

// Grouping keys of i8, and a signed measure.
// RUN: meld-run %S/group-by-extremes.mlir \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_returnflag=flag \
// RUN:   --encode tpch.lineitem.l_linestatus=flag \
// RUN:   --encode tpch.lineitem.l_partkey=signed | FileCheck %S/group-by-extremes.mlir
// RUN: meld-run %S/group-by-extremes.mlir --chunk-rows 1 --jobs 4 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_returnflag=flag \
// RUN:   --encode tpch.lineitem.l_linestatus=flag \
// RUN:   --encode tpch.lineitem.l_partkey=signed | FileCheck %S/group-by-extremes.mlir

// A date, in fragments of a chunk.
// RUN: meld-run %S/date-filter.mlir --chunk-rows 1 --jobs 4 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_shipdate=date | FileCheck %S/date-filter.mlir

// A join's probe side, whose deltas are stored a value per row.
// RUN: meld-run %S/hash-join.mlir --chunk-rows 2 --jobs 1 \
// RUN:   --table tpch.orders=%S/Inputs/orders.csv \
// RUN:   --table tpch.orderlines=%S/Inputs/orderlines.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.orders.o_orderkey=key | FileCheck %S/hash-join.mlir

// A nullable column in fragments of two rows, so that most of them start
// partway into a byte of its validity.
// RUN: %python %S/Inputs/lineitem-integers.py 100 > %t.csv
// RUN: meld-run %S/encoded-tpch-q6.mlir --table tpch.lineitem=%t.csv > %t.plain
// RUN: meld-run %S/encoded-tpch-q6.mlir --chunk-rows 2 --jobs 4 \
// RUN:   --table tpch.lineitem=%t.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_quantity=signed > %t.encoded
// RUN: diff %t.plain %t.encoded
