// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A decimal of more than 18 digits is held in 128 bits, and no scheme
// encodes one yet: the encoder reads values of 64 bits at most.

// RUN: meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv | FileCheck %s
// RUN: not meld-run %s --table tpch.lineitem=%S/Inputs/lineitem.csv \
// RUN:   --codec-schemes %S/Inputs/small-chunk-schemes.mlir \
// RUN:   --encode tpch.lineitem.l_extendedprice=key 2>&1 | FileCheck %s --check-prefix=WIDE

// CHECK: revenue: decimal128(38, 2)
// CHECK: discounts: decimal128(38, 2)
// CHECK: 235913.08
// CHECK: 0.55

// WIDE: meld-run: could not encode 'l_extendedprice' of table 'tpch.lineitem': scheme @key encodes i64, not decimal128(38, 2)

meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic_decimal.yaml"
  meld.function @sum in @arithmetic "sum:dec"

  meld.root names ["revenue", "discounts"] {
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_extendedprice", "l_discount"]
        : !meld.relation<!meld.decimal<38, 2>, !meld.nullable<!meld.decimal<38, 2>>>

    %totals = meld.aggregate %lineitem keys {
    ^bb0(%price: !meld.decimal<38, 2>, %discount: !meld.nullable<!meld.decimal<38, 2>>):
      meld.yield
    } measures {
    ^bb0(%price: !meld.decimal<38, 2>, %discount: !meld.nullable<!meld.decimal<38, 2>>):
      %revenue = meld.measure all @sum(%price)
          : (!meld.decimal<38, 2>) -> !meld.nullable<!meld.decimal<38, 2>>
      %discounts = meld.measure all @sum(%discount)
          : (!meld.nullable<!meld.decimal<38, 2>>) -> !meld.nullable<!meld.decimal<38, 2>>
      meld.yield %revenue, %discounts
          : !meld.nullable<!meld.decimal<38, 2>>, !meld.nullable<!meld.decimal<38, 2>>
    } : !meld.relation<!meld.nullable<!meld.decimal<38, 2>>, !meld.nullable<!meld.decimal<38, 2>>>

    meld.yield %totals
        : !meld.relation<!meld.nullable<!meld.decimal<38, 2>>, !meld.nullable<!meld.decimal<38, 2>>>
  }
}
