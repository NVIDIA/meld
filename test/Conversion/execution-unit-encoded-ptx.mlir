// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: nvptx
// RUN: meld-run %s --print-ptx | FileCheck %s

// The position within a chunk, then a 64-bit field's two funnel shifts.

// CHECK: .visible .entry meld_unit_0(
// CHECK: and.b32 %{{.*}}, %{{.*}}, 1023;
// CHECK: shf.r.wrap.b32
// CHECK: shf.r.wrap.b32

codec.scheme @orderkey : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i64>
  %min, %bits, %packed = codec.bitpack %deltas node 1 : !codec.strided<i64>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i64>, !codec.per_chunk<i64>, !codec.per_chunk<i8>, !codec.words
}

meld.plan version "0.99.0" {
  meld.root names ["orderkey"] {
    %t = meld.named_table ["lineitem"] columns ["l_orderkey"]
        {codec.schemes = {l_orderkey = @orderkey}} : !meld.relation<i64>
    meld.yield %t : !meld.relation<i64>
  }
}
