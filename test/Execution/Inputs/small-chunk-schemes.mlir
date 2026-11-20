// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Schemes of a few rows to a chunk, so that a small input spans several.

codec.scheme @flag : i8 chunk 4 {
^bb0(%column: !codec.strided<i8>):
  %min, %bits, %packed = codec.bitpack %column node 0 : !codec.strided<i8>
  codec.channels %min, %bits, %packed
      : !codec.per_chunk<i8>, !codec.per_chunk<i8>, !codec.words
}

codec.scheme @signed : i32 chunk 2 {
^bb0(%column: !codec.strided<i32>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i32>
  %zigzag = codec.zigzag %deltas node 1 : !codec.strided<i32>
  %min, %bits, %packed = codec.bitpack %zigzag node 2 : !codec.strided<i32>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i32>, !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}

codec.scheme @date : i32 chunk 4 {
^bb0(%column: !codec.strided<i32>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i32>
  %min, %bits, %packed = codec.bitpack %deltas node 1 : !codec.strided<i32>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i32>, !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}

// A date stored narrower than it is read, as an i16 it is sign-extended from.
codec.scheme @narrowdate : i16 chunk 4 {
^bb0(%column: !codec.strided<i16>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i16>
  %min, %bits, %packed = codec.bitpack %deltas node 1 : !codec.strided<i16>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i16>, !codec.per_chunk<i16>, !codec.per_chunk<i8>, !codec.words
}

// The deltas are stored as they are, a value per row.
codec.scheme @key : i64 chunk 4 {
^bb0(%column: !codec.strided<i64>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i64>
  codec.channels %references, %deltas : !codec.per_chunk<i64>, !codec.strided<i64>
}
