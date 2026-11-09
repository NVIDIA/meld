// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   | FileCheck %s
// RUN: %if cuda %{ meld-run %s --target gpu --gpu-block-size 1 --gpu-grid-size 1 \
// RUN:   --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s %}

// The casts from and to a decimal that cannot fail: to a finer scale, to a
// double, and from an integer with room for its every value. A single GPU
// lane writes the rows in order.

// CHECK: finer: decimal64(17, 4)
// CHECK: approximate: double
// CHECK: counted: decimal64(12, 2)
// CHECK: 17954.5500
// CHECK: 45983.1600
// CHECK: 17954.55
// CHECK: 45983.16
// CHECK: -7.00
// CHECK: -7.00

meld.plan version "0.99.0" {
  meld.root names ["finer", "approximate", "counted"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_extendedprice"]
        : !meld.relation<!meld.decimal<15, 2>>

    %projected = meld.project %lineitem {
    ^bb0(%price: !meld.decimal<15, 2>):
      %finer = meld.cast %price : !meld.decimal<15, 2> to !meld.decimal<17, 4> failure error
      %approximate = meld.cast %price : !meld.decimal<15, 2> to f64 failure error
      %count = meld.literal -7 : i32
      %counted = meld.cast %count : i32 to !meld.decimal<12, 2> failure error
      meld.yield %finer, %approximate, %counted
          : !meld.decimal<17, 4>, f64, !meld.decimal<12, 2>
    } : !meld.relation<!meld.decimal<17, 4>, f64, !meld.decimal<12, 2>>

    %first = meld.fetch %projected offset 0 count 2
        : !meld.relation<!meld.decimal<17, 4>, f64, !meld.decimal<12, 2>>
    meld.yield %first : !meld.relation<!meld.decimal<17, 4>, f64, !meld.decimal<12, 2>>
  }
}
