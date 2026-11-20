// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// REQUIRES: nvptx
// RUN: meld-opt --codec-to-decoder %s | FileCheck %s

// Parameters are the channels by node, each with its offsets if it has any,
// then the output and the row count.

// CHECK-LABEL: func.func @meld_decode_raw(
// CHECK-SAME:    %[[DATA:[a-z0-9]+]]: !llvm.ptr {codec.field = "data", codec.node = 0 : i32, llvm.noalias, llvm.readonly},
// CHECK-SAME:    %[[OFFSETS:[a-z0-9]+]]: !llvm.ptr {codec.field = "offsets", codec.node = 0 : i32, llvm.noalias, llvm.readonly},
// CHECK-SAME:    %{{[a-z0-9]+}}: !llvm.ptr {codec.output, llvm.noalias, llvm.writeonly},
// CHECK-SAME:    %{{[a-z0-9]+}}: i64 {codec.rows})
// CHECK:         %[[CHUNK:.*]] = nvvm.read.ptx.sreg.ctaid.x : i32
// CHECK:         %[[LANE:.*]] = nvvm.read.ptx.sreg.tid.x : i32
// CHECK:         scf.if
// CHECK:           llvm.getelementptr inbounds %[[OFFSETS]][%[[CHUNK]]]
// CHECK:           %[[BASE:.*]] = llvm.getelementptr inbounds %[[DATA]]
// CHECK:           scf.for %[[ROW:.*]] = %[[LANE]] to %{{.*}} step %{{.*}} : i32 {
// CHECK:             llvm.getelementptr inbounds %[[BASE]][%[[ROW]]]
// CHECK:             llvm.store
codec.scheme @raw : i16 chunk 1024 {
^bb0(%column: !codec.strided<i16>):
  %data = codec.raw %column node 0 : !codec.strided<i16>
  codec.channels %data : !codec.compact<i16>
}

// A field is two words funnel-shifted, the later one high, then masked and
// added to the minimum.
// CHECK-LABEL: func.func @meld_decode_packed(
// CHECK-SAME:    {codec.field = "chunk_min", codec.node = 0 : i32, llvm.noalias, llvm.readonly}
// CHECK-SAME:    {codec.field = "chunk_bits", codec.node = 0 : i32, llvm.noalias, llvm.readonly}
// CHECK-SAME:    {codec.field = "packed", codec.node = 0 : i32, llvm.noalias, llvm.readonly}
// CHECK-SAME:    {codec.field = "bp_offsets", codec.node = 0 : i32, llvm.noalias, llvm.readonly}
// CHECK:         scf.for
// CHECK:           %[[WORD:.*]] = arith.shrui
// CHECK:           %[[SHIFT:.*]] = arith.andi
// CHECK-DAG:       %[[LOW_AT:.*]] = llvm.getelementptr inbounds %{{.*}}[%[[WORD]]]
// CHECK-DAG:       %[[LOW:.*]] = llvm.load %[[LOW_AT]]
// CHECK-DAG:       %[[NEXT:.*]] = arith.addi %[[WORD]], %{{.*}} : i32
// CHECK-DAG:       %[[HIGH_AT:.*]] = llvm.getelementptr inbounds %{{.*}}[%[[NEXT]]]
// CHECK-DAG:       %[[HIGH:.*]] = llvm.load %[[HIGH_AT]]
// CHECK:           llvm.intr.fshr(%[[HIGH]], %[[LOW]], %[[SHIFT]])
// CHECK:           arith.andi
// CHECK:           arith.addi
// CHECK:           llvm.store
codec.scheme @packed : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %min, %bits, %packed = codec.bitpack %column node 0 : !codec.strided<i32>
  codec.channels %min, %bits, %packed : !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}

// A 128-bit mask starts from all 128 bits set.
// CHECK-LABEL: func.func @meld_decode_decimal(
// CHECK:         %[[ONES:.*]] = arith.constant -1 : i128
// CHECK:         arith.shrui %[[ONES]], %{{.*}} : i128
codec.scheme @decimal : i128 chunk 1024 {
^bb0(%column: !codec.strided<i128>):
  %min, %bits, %packed = codec.bitpack %column node 0 : !codec.strided<i128>
  codec.channels %min, %bits, %packed : !codec.per_chunk<i128>, !codec.per_chunk<i8>, !codec.words
}

// Per-chunk values are loaded once, before the loop.
// CHECK-LABEL: func.func @meld_decode_offset(
// CHECK-SAME:    %[[REFS:[a-z0-9]+]]: !llvm.ptr {codec.field = "references", codec.node = 0 : i32, llvm.noalias, llvm.readonly},
// CHECK-SAME:    %[[MIN:[a-z0-9]+]]: !llvm.ptr {codec.field = "chunk_min", codec.node = 1 : i32, llvm.noalias, llvm.readonly},
// CHECK:         %[[CHUNK:.*]] = nvvm.read.ptx.sreg.ctaid.x : i32
// CHECK:         scf.if
// CHECK:           llvm.getelementptr inbounds %[[REFS]][%[[CHUNK]]]
// CHECK:           llvm.getelementptr inbounds %[[MIN]][%[[CHUNK]]]
// CHECK:           scf.for
// CHECK:             llvm.intr.fshr
// CHECK:             arith.addi
// CHECK:             arith.addi
// CHECK:             llvm.store
codec.scheme @offset : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i64>
  %min, %bits, %packed = codec.bitpack %deltas node 1 : !codec.strided<i64>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i64>, !codec.per_chunk<i64>, !codec.per_chunk<i8>, !codec.words
}

// A strided channel is read at the row.
// CHECK-LABEL: func.func @meld_decode_deltas(
// CHECK-SAME:    %{{[a-z0-9]+}}: !llvm.ptr {codec.field = "references", codec.node = 0 : i32, llvm.noalias, llvm.readonly},
// CHECK-SAME:    %[[DELTAS:[a-z0-9]+]]: !llvm.ptr {codec.field = "deltas", codec.node = 0 : i32, llvm.noalias, llvm.readonly},
// CHECK:         %[[START:.*]] = arith.muli
// CHECK:         llvm.getelementptr inbounds %[[DELTAS]][%[[START]]]
codec.scheme @deltas : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i64>
  codec.channels %references, %deltas : !codec.per_chunk<i64>, !codec.strided<i64>
}

// Unzigzagged between the bit-packing and the reference.
// CHECK-LABEL: func.func @meld_decode_quantity(
// CHECK:         scf.for
// CHECK:           llvm.intr.fshr
// CHECK:           arith.andi
// CHECK:           arith.addi
// CHECK:           arith.shrui
// CHECK:           arith.xori
// CHECK:           arith.addi
// CHECK:           llvm.store
codec.scheme @quantity : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i32>
  %zigzag = codec.zigzag %deltas node 1 : !codec.strided<i32>
  %min, %bits, %packed = codec.bitpack %zigzag node 2 : !codec.strided<i32>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i32>, !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}

// CHECK-LABEL: func.func @meld_decode_codes(
// CHECK-SAME:    %[[CODES:[a-z0-9]+]]: !llvm.ptr {codec.field = "zigzag", codec.node = 0 : i32, llvm.noalias, llvm.readonly}
// CHECK:         %[[START:.*]] = arith.muli
// CHECK:         llvm.getelementptr inbounds %[[CODES]][%[[START]]]
codec.scheme @codes : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %codes = codec.zigzag %column node 0 : !codec.strided<i64>
  codec.channels %codes : !codec.strided<i64>
}
