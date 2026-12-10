// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table tpch.customer=%S/Inputs/customer-phones.csv | FileCheck %s
// RUN: meld-run %s --table tpch.customer=%S/Inputs/customer-phones.csv \
// RUN:   --chunk-rows 3 --jobs 4 | FileCheck %s
// RUN: meld-run %s --table tpch.customer=%S/Inputs/customer-phones.csv \
// RUN:   --chunk-rows 3 --jobs 4 --wide-string-offsets | FileCheck %s

// A unit answering strings as rows: a column as it was read and a
// substring of it. Row 8 is dropped. The strings' offsets may be 64-bit as
// well as 32-bit.

// CHECK:      phone:
// CHECK:      "13-761-547-5974"
// CHECK:      "31-101-672-2951"
// CHECK:      "23-768-687-3665"
// CHECK:      null
// CHECK:      "1"
// CHECK:      "ü3-ä"
// CHECK:      "13"

// CHECK:      country:
// CHECK:      "13"
// CHECK:      "31"
// CHECK:      "23"
// CHECK:      null
// CHECK:      "1"
// CHECK:      "ü3"
// CHECK:      "13"

meld.plan version "0.99.0" {
  meld.extension_urn @string
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_string.yaml"
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @substring in @string "substring:str_i64_i64"
  meld.function @not_equal in @comparison "not_equal:any_any"

  meld.root names ["phone", "country"] {
    %customer = meld.named_table ["tpch", "customer"] columns ["c_custkey", "c_phone"]
        : !meld.relation<i64, !meld.nullable<!meld.varchar>>

    %kept = meld.filter %customer {
    ^bb0(%key: i64, %phone: !meld.nullable<!meld.varchar>):
      %eight = meld.literal 8 : i64
      %keep = meld.call @not_equal(%key, %eight) : (i64, i64) -> i1
      meld.yield %keep : i1
    }

    %rows = meld.project %kept {
    ^bb0(%key: i64, %phone: !meld.nullable<!meld.varchar>):
      %one = meld.literal 1 : i64
      %two = meld.literal 2 : i64
      %country = meld.call @substring(%phone, %one, %two)
          : (!meld.nullable<!meld.varchar>, i64, i64) -> !meld.nullable<!meld.varchar>
      meld.yield %phone, %country : !meld.nullable<!meld.varchar>, !meld.nullable<!meld.varchar>
    } : !meld.relation<!meld.nullable<!meld.varchar>, !meld.nullable<!meld.varchar>>

    meld.yield %rows : !meld.relation<!meld.nullable<!meld.varchar>, !meld.nullable<!meld.varchar>>
  }
}
