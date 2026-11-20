// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict | FileCheck %s

// Equality is the one thing codes answer: two of one domain are equal
// exactly when their strings are. Both columns are read as the same domain
// here, so comparing them is a comparison of what they stand for.
//
// The ten pairs are (0,0) (0,0) (1,0) (0,1) (1,0) (1,1) (0,0) (1,0) (0,1)
// (1,1), of which five match.

// CHECK: flag: string not null

// CHECK:      flag:
// CHECK:      "A",
// CHECK-NEXT: "A",
// CHECK-NEXT: "N",
// CHECK-NEXT: "A",
// CHECK-NEXT: "N"

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic "urn:arithmetic"
  meld.function @eq in @arithmetic "equal:i32_i32"

  meld.root names ["flag"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_linestatus"]
        : !meld.relation<!meld.dict_string<"returnflag">, !meld.dict_string<"returnflag">>

    %kept = meld.filter %lineitem {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %status: !meld.dict_string<"returnflag">):
      %keep = meld.call @eq(%flag, %status)
          : (!meld.dict_string<"returnflag">, !meld.dict_string<"returnflag">) -> i1
      meld.yield %keep : i1
    }

    %flags = meld.project %kept {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %status: !meld.dict_string<"returnflag">):
      meld.yield %flag : !meld.dict_string<"returnflag">
    } : !meld.relation<!meld.dict_string<"returnflag">>

    meld.yield %flags : !meld.relation<!meld.dict_string<"returnflag">>
  }
}
