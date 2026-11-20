// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt --split-input-file --verify-diagnostics %s

// expected-error @+1 {{compresses integers of 8, 16, 32, 64 or 128 bits, not 'f32'}}
codec.scheme @float : f32 chunk 1024 {
^bb0(%column: !codec.strided<f32>):
  %data = codec.raw %column node 0 : !codec.strided<f32>
  codec.channels %data : !codec.compact<f32>
}

// -----

// expected-error @+1 {{has one argument, the column, of type '!codec.strided<i32>'}}
codec.scheme @mismatch : i32 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %data = codec.raw %column node 0 : !codec.strided<i64>
  codec.channels %data : !codec.compact<i64>
}

// -----

// expected-error @+1 {{encodes its column with exactly one codec}}
codec.scheme @twice : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %a = codec.raw %column node 0 : !codec.strided<i32>
  %b = codec.raw %column node 1 : !codec.strided<i32>
  codec.channels %a, %b : !codec.compact<i32>, !codec.compact<i32>
}

// -----

// expected-error @+1 {{has chunks of at most 1048576 rows, not 2097152}}
codec.scheme @huge : i32 chunk 2097152 {
^bb0(%column: !codec.strided<i32>):
  %data = codec.raw %column node 0 : !codec.strided<i32>
  codec.channels %data : !codec.compact<i32>
}

// -----

codec.scheme @renumbered : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i32>
  // expected-error @+1 {{reuses node 0, already given to codec.for}}
  %data = codec.raw %deltas node 0 : !codec.strided<i32>
  codec.channels %references, %data : !codec.per_chunk<i32>, !codec.compact<i32>
}

// -----

codec.scheme @dropped : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  // expected-error @+1 {{result #0 is consumed once, by a codec or as a channel}}
  %references, %deltas = codec.for %column node 0 : !codec.strided<i32>
  %data = codec.raw %deltas node 1 : !codec.strided<i32>
  codec.channels %data : !codec.compact<i32>
}
