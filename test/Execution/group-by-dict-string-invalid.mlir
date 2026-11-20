// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: not meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNBOUND
// RUN: not meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag-partial.dict 2>&1 \
// RUN:   | FileCheck %s --check-prefix=STRANGER

// Grouping by codes needs no dictionary, but answering with the strings
// does. A plan and the dictionaries it runs against come from one store,
// so a domain with none bound is that store disagreeing with itself.
// UNBOUND: LLVM ERROR: no dictionary bound to domain 'returnflag'

// A dictionary that does not hold the column's codes is not the one the
// column was encoded against, which leaves nothing worth computing.
// STRANGER: LLVM ERROR: the dictionary of 'returnflag' has no code 1

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @count in @arithmetic "count:fp64"

  meld.root names ["flag", "lines"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_quantity"]
        : !meld.relation<!meld.dict_string<"returnflag">, !meld.nullable<f64>>

    %grouped = meld.aggregate %lineitem keys {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %quantity: !meld.nullable<f64>):
      meld.yield %flag : !meld.dict_string<"returnflag">
    } measures {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %quantity: !meld.nullable<f64>):
      %lines = meld.measure all @count(%quantity) : (!meld.nullable<f64>) -> i64
      meld.yield %lines : i64
    } : !meld.relation<!meld.dict_string<"returnflag">, i64>

    meld.yield %grouped : !meld.relation<!meld.dict_string<"returnflag">, i64>
  }
}
