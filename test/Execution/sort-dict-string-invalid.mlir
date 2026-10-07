// RUN: not meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv 2>&1 \
// RUN:   | FileCheck %s

// Ordering by a dictionary-encoded column is ordering by its codes, and a
// dictionary numbers a string when it first arrives: the least code is the
// string stored first, not the one that sorts first. Answering what was
// asked means ordering by what the codes mean, which is a decode this does
// not do yet.

// CHECK: error: ordering by dictionary-encoded field 0 not supported yet

meld.plan version "0.99.0" {
  meld.root names ["flag"] {
    %lineitem = meld.named_table ["tpch", "lineitem"] columns ["l_returnflag"]
        : !meld.relation<!meld.dict_string<"returnflag">>

    %ordered = meld.sort %lineitem {
    ^bb0(%flag: !meld.dict_string<"returnflag">):
      meld.yield %flag : !meld.dict_string<"returnflag">
    } directions [asc_nulls_last]

    meld.yield %ordered : !meld.relation<!meld.dict_string<"returnflag">>
  }
}
