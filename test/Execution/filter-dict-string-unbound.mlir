// RUN: not meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv 2>&1 \
// RUN:   | FileCheck %s

// Reading the column needs no dictionary, since the codes are in the file.
// Comparing it against a string does, and nothing is bound here.

// CHECK: error: no dictionary bound to domain 'returnflag'

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @eq in @arithmetic "equal:i32_i32"

  meld.root names ["flag"] {
    %lineitem = meld.named_table ["tpch", "lineitem"] columns ["l_returnflag"]
        : !meld.relation<!meld.dict_string<"returnflag">>

    %returned = meld.filter %lineitem {
    ^bb0(%flag: !meld.dict_string<"returnflag">):
      %n = meld.literal #meld.dict_string<"returnflag", "N">
      %keep = meld.call @eq(%flag, %n)
          : (!meld.dict_string<"returnflag">, !meld.dict_string<"returnflag">) -> i1
      meld.yield %keep : i1
    }

    meld.yield %returned : !meld.relation<!meld.dict_string<"returnflag">>
  }
}
