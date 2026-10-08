// REQUIRES: cuda
//
// Grouping on the GPU, over the plans the CPU runs. The table is the same
// table — the output buffers, one slot per row — but it is in the card's
// memory and every lane of the launch is reaching into it at once: a slot
// is claimed with one atomic and a measure folded with another. The
// answers are the same either way, and in the same order, because the same
// keys hash to the same slots.
//
// RUN: meld-run %S/group-by.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv | FileCheck %s
// RUN: meld-run %S/group-by.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %S/group-by.mlir --target gpu --chunk-rows 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv | FileCheck %s
//
// And the same again over a table that starts at one slot, which the
// groups outgrow: every lane of that launch is told there is no room for
// its row, nothing it wrote is read back, and the launch runs again over
// twice the slots until they fit.
//
// RUN: meld-run %S/group-by.mlir --target gpu --group-table-slots 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv | FileCheck %s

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

// Where the root asks for the keys and the measures in an order of its
// own, the lanes know nothing of it: they fill in the one table, in the
// one order a table is built in, and the columns are read off it in the
// order asked for once it is back. So the answer is the CPU's.
//
// RUN: meld-run %S/group-by-chosen.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=CHOSEN
// RUN: meld-run %S/group-by-chosen.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=CHOSEN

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

// An average per group is two of the table's columns and two atomics a
// row, neither of which is an average: a lane adds the value into the
// group's sum and adds one to the group's count, and no lane ever holds
// both halves of a quotient at once. The division is not the card's work
// at all — it waits until the table is back and every chunk is folded,
// and then runs once per group.
//
// RUN: meld-run %S/group-by-average.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=MEAN
// RUN: meld-run %S/group-by-average.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=MEAN
// RUN: meld-run %S/group-by-average.mlir --target gpu --chunk-rows 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=MEAN

// MEAN:      mean:
// MEAN:      10.333333333333334,
// MEAN-NEXT: 5.5,
// MEAN-NEXT: 3.5,
// MEAN-NEXT: 4.5

// MEAN:      lines:
// MEAN:      3,
// MEAN-NEXT: 2,
// MEAN-NEXT: 2,
// MEAN-NEXT: 2

// An average whose sum does not fit the type it answers in, which on a
// card is the atomic's business: the slot a lane folds into is as wide as
// the sum needs, not as wide as the answer, so the atomic is a 64-bit one
// either way. A narrow average is in fact easier here than a narrow sum
// would be, because the widening takes the fold above the 32 bits a card
// does them in.
//
// RUN: meld-run %S/group-by-average-narrow.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s --check-prefix=NARROW
// RUN: meld-run %S/group-by-average-narrow.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s --check-prefix=NARROW
// RUN: meld-run %S/group-by-average-narrow.mlir --target gpu --chunk-rows 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-wide.csv \
// RUN:   | FileCheck %s --check-prefix=NARROW

// NARROW:      mean_partkey:
// NARROW:      2000000000,
// NARROW-NEXT: 1500000000

// NARROW:      mean_discount:
// NARROW:      2e+38,
// NARROW-NEXT: 3e+38

// The least and the greatest, folded with the same one atomic as a sum. A
// group that met no value at all still answers NULL, because what says so
// is the measure's validity bit and no lane ever set it.
//
// RUN: meld-run %S/group-by-extremes.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   | FileCheck %s --check-prefix=EXTREMES
// RUN: meld-run %S/group-by-extremes.mlir --target gpu --gpu-block-size 32 \
// RUN:   --gpu-grid-size 2 --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   | FileCheck %s --check-prefix=EXTREMES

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

// A count is the measure that has an answer before it has seen a value,
// and a card is where that is easiest to get wrong: the bit a lane sets is
// the same bit the least and the greatest above leave alone, and a lane
// folding a NULL into a count has to set it anyway. The group whose
// quantities are all missing answers zero where those answer NULL.
//
// RUN: meld-run %S/group-by-count-nulls.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   | FileCheck %s --check-prefix=COUNTED
// RUN: meld-run %S/group-by-count-nulls.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   | FileCheck %s --check-prefix=COUNTED
// RUN: meld-run %S/group-by-count-nulls.mlir --target gpu --chunk-rows 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-extremes.csv \
// RUN:   | FileCheck %s --check-prefix=COUNTED

// COUNTED:      quantity:
// COUNTED:      26,
// COUNTED-NEXT: 14,
// COUNTED-NEXT: null,
// COUNTED-NEXT: -12

// COUNTED:      lines:
// COUNTED:      3,
// COUNTED-NEXT: 2,
// COUNTED-NEXT: 0,
// COUNTED-NEXT: 2
// COUNTED-NEXT: ]

// A NaN is the group's answer at both ends, which is the one thing that
// tells the folds apart: the card's atomic least is the NaN-propagating
// one and so is the CPU's, and the answer is the same as the CPU test
// makes for the same input. Lanes reach a slot in whatever order they
// reach it, so a NaN has to be the answer whether it arrived first or
// last.
//
// RUN: meld-run %S/group-by-extremes.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-nan.csv \
// RUN:   | FileCheck %s --check-prefix=NAN
// RUN: meld-run %S/group-by-extremes.mlir --target gpu --gpu-block-size 1 \
// RUN:   --gpu-grid-size 1 --table tpch.lineitem=%S/Inputs/lineitem-nan.csv \
// RUN:   | FileCheck %s --check-prefix=NAN
// RUN: meld-run %S/group-by-extremes.mlir --target gpu --chunk-rows 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-nan.csv \
// RUN:   | FileCheck %s --check-prefix=NAN

// NAN:      cheapest:
// NAN:      nan,
// NAN-NEXT: 7,
// NAN-NEXT: null,
// NAN-NEXT: -9

// NAN:      dearest:
// NAN:      nan,
// NAN-NEXT: 7,
// NAN-NEXT: null,
// NAN-NEXT: -3

// A missing key is a group like any other here too: what a lane hands the
// runtime is the key and a bit saying it is NULL, and the bit is part of
// what the slots are compared on.
//
// RUN: meld-run %S/group-by-null-key.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-null-flag.csv \
// RUN:   | FileCheck %s --check-prefix=NULLKEY

// NULLKEY:      flag:
// NULLKEY:      0,
// NULLKEY-NEXT: null,
// NULLKEY-NEXT: 1
// NULLKEY-NEXT: ]

// NULLKEY:      quantity:
// NULLKEY:      12,
// NULLKEY-NEXT: 8,
// NULLKEY-NEXT: 11

// A dictionary code is a key the card compares like any other integer, and
// the strings it stands for are read off afterwards on this machine, where
// the rows have stopped being a launch's and become the answer.
//
// RUN: meld-run %S/group-by-dict-string.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict \
// RUN:   | FileCheck %s --check-prefix=DICT

// DICT: flag: string not null

// DICT:      flag:
// DICT:      "A",
// DICT-NEXT: "N"

// DICT:      quantity:
// DICT:      42,
// DICT-NEXT: 16

// No row reaches the aggregate, so no slot is ever claimed and the table
// squeezes down to nothing. A grouped aggregation answers with no rows at
// all rather than with one group that saw nothing.
//
// RUN: meld-run %S/group-by-no-rows.mlir --target gpu \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s --check-prefix=EMPTY

// EMPTY: flag: int8 not null
// EMPTY: total: double
// EMPTY-NOT: {{[0-9]}}
