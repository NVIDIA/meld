// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-run %s \
// RUN:   --table w0=%S/Inputs/counting.csv \
// RUN:   --table w1=%S/Inputs/counting.csv \
// RUN:   --table w2=%S/Inputs/counting.csv \
// RUN:   --table w3=%S/Inputs/counting.csv \
// RUN:   --table w4=%S/Inputs/counting.csv \
// RUN:   --table w5=%S/Inputs/counting.csv \
// RUN:   --table w6=%S/Inputs/counting.csv \
// RUN:   --table w7=%S/Inputs/counting.csv \
// RUN:   --table w8=%S/Inputs/counting.csv \
// RUN:   --jobs 1 | FileCheck %s

// Nine tables of 256 distinct keys, paired on them. As a pairing of
// everything with everything this is 256 to the ninth, more pairs than a
// count of rows holds and the launch pairs-too-many.mlir is refused for;
// reached by key it is 256 rows.

// CHECK: k: int64 not null
// CHECK: 0,
// CHECK: 1,
// CHECK: 254,
// CHECK: 255

meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.function @equal in @comparison "equal:i64_i64"

  meld.root names ["k"] {
    %t0 = meld.named_table ["w0"] columns ["k"] : !meld.relation<i64>
    %t1 = meld.named_table ["w1"] columns ["k"] : !meld.relation<i64>
    %t2 = meld.named_table ["w2"] columns ["k"] : !meld.relation<i64>
    %t3 = meld.named_table ["w3"] columns ["k"] : !meld.relation<i64>
    %t4 = meld.named_table ["w4"] columns ["k"] : !meld.relation<i64>
    %t5 = meld.named_table ["w5"] columns ["k"] : !meld.relation<i64>
    %t6 = meld.named_table ["w6"] columns ["k"] : !meld.relation<i64>
    %t7 = meld.named_table ["w7"] columns ["k"] : !meld.relation<i64>
    %t8 = meld.named_table ["w8"] columns ["k"] : !meld.relation<i64>

    %p1 = meld.cross_join %t0, %t1 : !meld.relation<i64>, !meld.relation<i64>
    %m1 = meld.filter %p1 {
    ^bb0(%a0: i64, %a1: i64):
      %same = meld.call @equal(%a0, %a1) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %p2 = meld.cross_join %m1, %t2 : !meld.relation<i64, i64>, !meld.relation<i64>
    %m2 = meld.filter %p2 {
    ^bb0(%a0: i64, %a1: i64, %a2: i64):
      %same = meld.call @equal(%a0, %a2) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %p3 = meld.cross_join %m2, %t3 : !meld.relation<i64, i64, i64>, !meld.relation<i64>
    %m3 = meld.filter %p3 {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64):
      %same = meld.call @equal(%a0, %a3) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %p4 = meld.cross_join %m3, %t4 : !meld.relation<i64, i64, i64, i64>, !meld.relation<i64>
    %m4 = meld.filter %p4 {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %a4: i64):
      %same = meld.call @equal(%a0, %a4) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %p5 = meld.cross_join %m4, %t5 : !meld.relation<i64, i64, i64, i64, i64>, !meld.relation<i64>
    %m5 = meld.filter %p5 {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %a4: i64, %a5: i64):
      %same = meld.call @equal(%a0, %a5) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %p6 = meld.cross_join %m5, %t6
        : !meld.relation<i64, i64, i64, i64, i64, i64>, !meld.relation<i64>
    %m6 = meld.filter %p6 {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %a4: i64, %a5: i64, %a6: i64):
      %same = meld.call @equal(%a0, %a6) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %p7 = meld.cross_join %m6, %t7
        : !meld.relation<i64, i64, i64, i64, i64, i64, i64>, !meld.relation<i64>
    %m7 = meld.filter %p7 {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %a4: i64, %a5: i64, %a6: i64, %a7: i64):
      %same = meld.call @equal(%a0, %a7) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %p8 = meld.cross_join %m7, %t8
        : !meld.relation<i64, i64, i64, i64, i64, i64, i64, i64>, !meld.relation<i64>
    %m8 = meld.filter %p8 {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %a4: i64, %a5: i64, %a6: i64, %a7: i64, %a8: i64):
      %same = meld.call @equal(%a0, %a8) : (i64, i64) -> i1
      meld.yield %same : i1
    }

    %answer = meld.project %m8 {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %a4: i64, %a5: i64, %a6: i64, %a7: i64, %a8: i64):
      meld.yield %a0 : i64
    } : !meld.relation<i64>

    meld.yield %answer : !meld.relation<i64>
  }
}
