// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Ordering by a column stored as codes. A dictionary numbers a string when
// it first arrives, so the least code is the string stored first and not
// the one that sorts first — but the answer is ordered after the codes have
// become the strings they stand for, so it is the strings that are ordered.
//
// The same plan over the same file, read against two dictionaries of the
// one domain that differ only in the order the strings were stored. The
// flags come out alphabetical both times, and the prices beside them are
// the other five, which is what says the order is the strings' and not the
// codes'.

// 'A' was stored first, so it is code 0 and the rows holding it are the
// ones priced 100, 200, 70, 5 and 40.
//
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag.dict | FileCheck %s

// CHECK: flag: string
// CHECK: price: double

// CHECK:      flag:
// CHECK:      "A",
// CHECK-NEXT: "A",
// CHECK-NEXT: "A",
// CHECK-NEXT: "A",
// CHECK-NEXT: "A",
// CHECK-NEXT: "N",
// CHECK-NEXT: "N",
// CHECK-NEXT: "N",
// CHECK-NEXT: "N",
// CHECK-NEXT: "N"

// CHECK:      price:
// CHECK:      100,
// CHECK-NEXT: 200,
// CHECK-NEXT: 70,
// CHECK-NEXT: 5,
// CHECK-NEXT: 40,
// CHECK-NEXT: 50,
// CHECK-NEXT: 30,
// CHECK-NEXT: 10,
// CHECK-NEXT: 20,
// CHECK-NEXT: 60

// 'N' was stored first here, so the codes are the other way round and the
// 'A' rows are the ones priced 50, 30, 10, 20 and 60. The flags are in the
// same order all the same.
//
// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem-returns.csv \
// RUN:   --dictionary returnflag=%S/Inputs/returnflag-unsorted.dict \
// RUN:   | FileCheck %s --check-prefix=STORED-N-FIRST

// STORED-N-FIRST:      flag:
// STORED-N-FIRST:      "A",
// STORED-N-FIRST-NEXT: "A",
// STORED-N-FIRST-NEXT: "A",
// STORED-N-FIRST-NEXT: "A",
// STORED-N-FIRST-NEXT: "A",
// STORED-N-FIRST-NEXT: "N",
// STORED-N-FIRST-NEXT: "N",
// STORED-N-FIRST-NEXT: "N",
// STORED-N-FIRST-NEXT: "N",
// STORED-N-FIRST-NEXT: "N"

// STORED-N-FIRST:      price:
// STORED-N-FIRST:      50,
// STORED-N-FIRST-NEXT: 30,
// STORED-N-FIRST-NEXT: 10,
// STORED-N-FIRST-NEXT: 20,
// STORED-N-FIRST-NEXT: 60,
// STORED-N-FIRST-NEXT: 100,
// STORED-N-FIRST-NEXT: 200,
// STORED-N-FIRST-NEXT: 70,
// STORED-N-FIRST-NEXT: 5,
// STORED-N-FIRST-NEXT: 40

meld.plan version "0.99.0" {
  meld.root names ["flag", "price"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_returnflag", "l_extendedprice"]
        : !meld.relation<!meld.dict_string<"returnflag">, f64>

    %ordered = meld.sort %lineitem {
    ^bb0(%flag: !meld.dict_string<"returnflag">, %price: f64):
      meld.yield %flag : !meld.dict_string<"returnflag">
    } directions [asc_nulls_last]

    meld.yield %ordered : !meld.relation<!meld.dict_string<"returnflag">, f64>
  }
}
