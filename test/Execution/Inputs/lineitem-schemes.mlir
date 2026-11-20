// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The schemes encoded-tpch-q6.mlir encodes lineitem by.

codec.scheme @quantity : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i32>
  %zigzag = codec.zigzag %deltas node 1 : !codec.strided<i32>
  %min, %bits, %packed = codec.bitpack %zigzag node 2 : !codec.strided<i32>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i32>, !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}

codec.scheme @price : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i64>
  %min, %bits, %packed = codec.bitpack %deltas node 1 : !codec.strided<i64>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i64>, !codec.per_chunk<i64>, !codec.per_chunk<i8>, !codec.words
}

codec.scheme @discount : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %min, %bits, %packed = codec.bitpack %column node 0 : !codec.strided<i64>
  codec.channels %min, %bits, %packed
      : !codec.per_chunk<i64>, !codec.per_chunk<i8>, !codec.words
}

codec.scheme @shipdate : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %data = codec.raw %column node 0 : !codec.strided<i32>
  codec.channels %data : !codec.compact<i32>
}
