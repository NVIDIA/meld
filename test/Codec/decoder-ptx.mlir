// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: nvptx
// RUN: split-file %s %t
// RUN: meld-codec %t/raw.mlir | FileCheck %s --check-prefix=RAW
// RUN: meld-codec %t/narrow.mlir | FileCheck %s --check-prefix=NARROW
// RUN: meld-codec --sm 90 %t/decimal.mlir | FileCheck %s --check-prefix=DECIMAL
// RUN: meld-codec %t/wide.mlir | FileCheck %s --check-prefix=WIDE

// The entry, launch shape and parameters, then PTX loading through the
// read-only cache.

//--- raw.mlir
// RAW:      // entry: meld_decode_raw
// RAW-NEXT: // block: 128 shared: 0 chunks per block: 1
// RAW-NEXT: // parameter: 0.data
// RAW-NEXT: // parameter: 0.offsets
// RAW-NEXT: // parameter: output
// RAW-NEXT: // parameter: rows
// RAW:      .target sm_75
// RAW:      .visible .entry meld_decode_raw(
// RAW:      .reqntid 128, 1, 1
// RAW:      ld.global.nc.b16
// RAW:      st.global.b16
codec.scheme @raw : i16 chunk 1024 {
^bb0(%column: !codec.strided<i16>):
  %data = codec.raw %column node 0 : !codec.strided<i16>
  codec.channels %data : !codec.compact<i16>
}

//--- narrow.mlir
// Up to 32 bits: one funnel shift.
// NARROW:      // entry: meld_decode_narrow
// NARROW-NEXT: // block: 128 shared: 0 chunks per block: 1
// NARROW-NEXT: // parameter: 0.chunk_min
// NARROW-NEXT: // parameter: 0.chunk_bits
// NARROW-NEXT: // parameter: 0.packed
// NARROW-NEXT: // parameter: 0.bp_offsets
// NARROW-NEXT: // parameter: output
// NARROW-NEXT: // parameter: rows
// NARROW:      ld.global.nc.b32
// NARROW:      shf.r.wrap.b32
// NARROW-NOT:  shf.r.wrap.b32
// NARROW:      st.global.b32
codec.scheme @narrow : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %min, %bits, %packed = codec.bitpack %column node 0 : !codec.strided<i32>
  codec.channels %min, %bits, %packed
      : !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}

//--- decimal.mlir
// DECIMAL:     // entry: meld_decode_decimal
// DECIMAL:     .target sm_90
// DECIMAL:     st.global.v2.b64
codec.scheme @decimal : i128 chunk 1024 {
^bb0(%column: !codec.strided<i128>):
  %min, %bits, %packed = codec.bitpack %column node 0 : !codec.strided<i128>
  codec.channels %min, %bits, %packed
      : !codec.per_chunk<i128>, !codec.per_chunk<i8>, !codec.words
}

//--- wide.mlir
// Up to 64 bits: two funnel shifts over three words.
// WIDE:        // entry: meld_decode_wide
// WIDE:        shf.r.wrap.b32
// WIDE:        shf.r.wrap.b32
// WIDE:        st.global.b64
codec.scheme @wide : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i64>
  %min, %bits, %packed = codec.bitpack %deltas node 1 : !codec.strided<i64>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i64>, !codec.per_chunk<i64>, !codec.per_chunk<i8>, !codec.words
}
