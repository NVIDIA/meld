// REQUIRES: cudf
//
// Grouping through cuDF's groupby, over the plans the CPU runs. cuDF
// hashes the groups together as Meld's own table does, and answers with
// them in whatever order its table left them in, which need not be the
// same from one call to the next. The runner puts them in the order of
// their keys, ascending with NULL last, so these answers are the CPU's
// wherever the CPU's slots happen to fall in that order too, and differ
// only in where a NULL key goes.
//
// RUN: meld-run %S/group-by.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv | FileCheck %s

// CHECK: flag: int8 not null
// CHECK: status: int8 not null
// CHECK: quantity: double
// CHECK: revenue: double
// CHECK: lines: int64 not null

// CHECK:      flag:
// CHECK:      0,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 1
// CHECK:      status:
// CHECK:      0,
// CHECK-NEXT: 1,
// CHECK-NEXT: 0,
// CHECK-NEXT: 1
// CHECK:      quantity:
// CHECK:      31,
// CHECK-NEXT: 11,
// CHECK-NEXT: 7,
// CHECK-NEXT: 9
// CHECK:      revenue:
// CHECK:      305,
// CHECK-NEXT: 110,
// CHECK-NEXT: 100,
// CHECK-NEXT: 70
// CHECK:      lines:
// CHECK:      3,
// CHECK-NEXT: 2,
// CHECK-NEXT: 2,
// CHECK-NEXT: 2
// CHECK-NEXT: ]

// NULL is a group like any other, where cuDF's default is to drop the rows
// whose key has one. It comes last here, where the CPU answers with it
// wherever its slot is.
//
// RUN: meld-run %S/group-by-null-key.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-null-flag.csv \
// RUN:   | FileCheck %s --check-prefix=NULLKEY

// NULLKEY:      flag:
// NULLKEY:      0,
// NULLKEY-NEXT: 1,
// NULLKEY-NEXT: null
// NULLKEY-NEXT: ]
// NULLKEY:      quantity:
// NULLKEY:      12,
// NULLKEY-NEXT: 11,
// NULLKEY-NEXT: 8
// NULLKEY:      lines:
// NULLKEY:      2,
// NULLKEY-NEXT: 2,
// NULLKEY-NEXT: 2

// The same group of NULLs answered with through a dictionary: the codes
// are grouped and ordered, and only then become the strings they stand
// for.
//
// RUN: meld-run %S/group-by-dict-string-null.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-null-flag.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict \
// RUN:   | FileCheck %s --check-prefix=DICT

// DICT:      flag:
// DICT:      "A",
// DICT-NEXT: "N",
// DICT-NEXT: null
// DICT:      quantity:
// DICT:      12,
// DICT-NEXT: 11,
// DICT-NEXT: 8

// A group that meets no value has no sum, least or greatest, and a count
// of zero. cuDF keeps the first three NULL as the CPU does, and counts in
// a type of its own that the runner puts in the plan's.
//
// RUN: meld-run %S/group-by-count-nulls.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   | FileCheck %s --check-prefix=COUNT
// RUN: meld-run %S/group-by-extremes.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   | FileCheck %s --check-prefix=EXTREMES

// COUNT:      quantity:
// COUNT:      26,
// COUNT-NEXT: 14,
// COUNT-NEXT: null,
// COUNT-NEXT: -12
// COUNT:      lines:
// COUNT:      3,
// COUNT-NEXT: 2,
// COUNT-NEXT: 0,
// COUNT-NEXT: 2

// EXTREMES:      cheapest:
// EXTREMES:      -4,
// EXTREMES-NEXT: 7,
// EXTREMES-NEXT: null,
// EXTREMES-NEXT: -9
// EXTREMES:      dearest:
// EXTREMES:      20,
// EXTREMES-NEXT: 7,
// EXTREMES-NEXT: null,
// EXTREMES-NEXT: -3
// EXTREMES:      smallest_part:
// EXTREMES:      3,
// EXTREMES-NEXT: 2,
// EXTREMES-NEXT: 5,
// EXTREMES-NEXT: -6
// EXTREMES:      largest_part:
// EXTREMES:      11,
// EXTREMES-NEXT: 2,
// EXTREMES-NEXT: 9,
// EXTREMES-NEXT: -2

// An average of floats near the top of their type. cuDF's grouped mean
// sums a column in the column's own type, where these overflow, so the
// runner widens a float to a double before the mean and narrows after.
//
// RUN: meld-run %S/group-by-average-narrow.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s --check-prefix=NARROW

// NARROW:      mean_partkey:
// NARROW:      2000000000,
// NARROW-NEXT: 1500000000
// NARROW:      mean_discount:
// NARROW:      2e+38,
// NARROW-NEXT: 3e+38

// A grouped aggregation that no row reaches answers with no rows, rather
// than one group that saw nothing.
//
// RUN: meld-run %S/group-by-no-rows.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=EMPTY

// EMPTY: flag: int8 not null
// EMPTY: total: double
// EMPTY-NOT: {{[0-9]}}

// What stands above the groups works as it does above a reduction: a
// choice among the columns is which view goes where, and an ordering with
// a limit is cuDF's sort and slice over the groups.
//
// RUN: meld-run %S/group-by-chosen.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=CHOSEN
// RUN: meld-run %S/group-by-sort.mlir --target cudf \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=SORT

// CHOSEN:      quantity:
// CHOSEN:      31,
// CHOSEN-NEXT: 11,
// CHOSEN-NEXT: 7,
// CHOSEN-NEXT: 9
// CHOSEN:      flag:
// CHOSEN:      0,
// CHOSEN-NEXT: 0,
// CHOSEN-NEXT: 1,
// CHOSEN-NEXT: 1
// CHOSEN:      lines:
// CHOSEN:      3,
// CHOSEN-NEXT: 2,
// CHOSEN-NEXT: 2,
// CHOSEN-NEXT: 2
// CHOSEN:      flag_again:
// CHOSEN:      0,
// CHOSEN-NEXT: 0,
// CHOSEN-NEXT: 1,
// CHOSEN-NEXT: 1

// SORT:      flag:
// SORT:      1,
// SORT-NEXT: 1,
// SORT-NEXT: 0
// SORT-NEXT: ]
// SORT:      status:
// SORT:      1,
// SORT-NEXT: 0,
// SORT-NEXT: 1
// SORT:      revenue:
// SORT:      70,
// SORT-NEXT: 100,
// SORT-NEXT: 110
// SORT-NEXT: ]
