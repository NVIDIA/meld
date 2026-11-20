// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s --table t.l=%S/Inputs/null-safe-left.csv | FileCheck %s
// RUN: meld-run %s --table t.l=%S/Inputs/null-safe-left.csv \
// RUN:   --chunk-rows 1 --jobs 4 | FileCheck %s
// RUN: %if cuda %{ meld-run %s --target gpu \
// RUN:   --table t.l=%S/Inputs/null-safe-left.csv | FileCheck %s %}
// RUN: %if cuda %{ meld-run %s --target cudf \
// RUN:   --table t.l=%S/Inputs/null-safe-left.csv | FileCheck %s %}

// `is_null` and `is_not_null` of the keys 0, 1, NULL and 2, which are never
// NULL themselves, and a filter keeping the row whose key is NULL.

// CHECK: null: bool not null
// CHECK-NEXT: not_null: bool not null
// CHECK: tag:
// CHECK: {{^}}      10{{,?$}}
// CHECK: {{^}}      20{{,?$}}
// CHECK: {{^}}      30{{,?$}}
// CHECK: {{^}}      40{{,?$}}
// CHECK: null:
// CHECK: {{^}}      false{{,?$}}
// CHECK: {{^}}      false{{,?$}}
// CHECK: {{^}}      true{{,?$}}
// CHECK: {{^}}      false{{,?$}}
// CHECK: not_null:
// CHECK: {{^}}      true{{,?$}}
// CHECK: {{^}}      true{{,?$}}
// CHECK: {{^}}      false{{,?$}}
// CHECK: {{^}}      true{{,?$}}

// CHECK: keyless: int64 not null
// CHECK: keyless:
// CHECK-NEXT: [
// CHECK-NEXT: [
// CHECK-NEXT: {{^}}      30{{$}}
// CHECK-NEXT: ]

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @is_null in @comparison "is_null:any"
  meld.function @is_not_null in @comparison "is_not_null:any"

  meld.root names ["tag", "null", "not_null"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %tested = meld.project %l {
    ^bb0(%k: !meld.nullable<i64>, %t: i64):
      %null = meld.call @is_null(%k) : (!meld.nullable<i64>) -> i1
      %not_null = meld.call @is_not_null(%k) : (!meld.nullable<i64>) -> i1
      meld.yield %t, %null, %not_null : i64, i1, i1
    } : !meld.relation<i64, i1, i1>
    meld.yield %tested : !meld.relation<i64, i1, i1>
  }

  meld.root names ["keyless"] {
    %l = meld.named_table ["t", "l"] columns ["l_key", "l_tag"]
        : !meld.relation<!meld.nullable<i64>, i64>
    %kept = meld.filter %l {
    ^bb0(%k: !meld.nullable<i64>, %t: i64):
      %null = meld.call @is_null(%k) : (!meld.nullable<i64>) -> i1
      meld.yield %null : i1
    }
    %tags = meld.project %kept {
    ^bb0(%k: !meld.nullable<i64>, %t: i64):
      meld.yield %t : i64
    } : !meld.relation<i64>
    meld.yield %tags : !meld.relation<i64>
  }
}
