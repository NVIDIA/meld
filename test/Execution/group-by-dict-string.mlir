// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   | FileCheck %s
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s

// Grouping by a dictionary-encoded column, whose ten codes are
// 0 0 1 0 1 1 0 1 0 1.
//
// The codes are the whole of what is in the file: the column is an
// ordinary int32 one, and the strings the codes stand for are not in
// there. So the answer is codes too, and saying which strings they are is
// somebody else's turn.
//
// What is being tested is that a code is a group key like any other.
// Equality of codes is equality of strings, which is what a dictionary is
// for, so grouping needs the strings for nothing.

// CHECK: flag: int32 not null
// CHECK: quantity: double
// CHECK: lines: int64 not null

// CHECK:      flag:
// CHECK:      0,
// CHECK-NEXT: 1

// Code 0 takes 10, 20, 7, 1 and 4; code 1 takes 5, NULL, 3, 2 and 6.
// CHECK:      quantity:
// CHECK:      42,
// CHECK-NEXT: 16

// Five rows each, of which code 1 has one with no quantity to count.
// CHECK:      lines:
// CHECK:      5,
// CHECK-NEXT: 4

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["flag", "quantity", "lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_quantity"]
        : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %quantity: !meld.nullable<f64>):
      meld.yield %flag : !meld.dict_string<"returnflag">
    } measures {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %quantity: !meld.nullable<f64>):
      %total = meld.measure all @sum(%quantity)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %lines = meld.measure all @count(%quantity)
          : (!meld.nullable<f64>) -> i64
      meld.yield %total, %lines : !meld.nullable<f64>, i64
    } : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>, i64>

    meld.yield %grouped
        : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>, i64>
  }
}
