// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: meld-opt %s | meld-opt | FileCheck %s

// Schemes round-trip, with the codecs' result types inferred.

// CHECK-LABEL: codec.scheme @raw : i16 chunk 1024 {
// CHECK-NEXT:  ^bb0(%[[COLUMN:.*]]: !codec.strided<i16>):
// CHECK-NEXT:    %[[DATA:.*]] = codec.raw %[[COLUMN]] node 0 : !codec.strided<i16>
// CHECK-NEXT:    codec.channels %[[DATA]] : !codec.compact<i16>
codec.scheme @raw : i16 chunk 1024 {
^bb0(%column: !codec.strided<i16>):
  %data = codec.raw %column node 0 : !codec.strided<i16>
  codec.channels %data : !codec.compact<i16>
}

// CHECK-LABEL: codec.scheme @packed : i32 chunk 1024 {
// CHECK:         %[[MIN:.*]], %[[BITS:.*]], %[[PACKED:.*]] = codec.bitpack %{{.*}} node 0 : !codec.strided<i32>
// CHECK-NEXT:    codec.channels %[[MIN]], %[[BITS]], %[[PACKED]] : !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
codec.scheme @packed : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %min, %bits, %packed = codec.bitpack %column node 0 : !codec.strided<i32>
  codec.channels %min, %bits, %packed : !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}

// CHECK-LABEL: codec.scheme @quantity : i32 chunk 1024 {
// CHECK:         %[[REFS:.*]], %[[DELTAS:.*]] = codec.for %{{.*}} node 0 : !codec.strided<i32>
// CHECK-NEXT:    %[[MIN:.*]], %[[BITS:.*]], %[[PACKED:.*]] = codec.bitpack %[[DELTAS]] node 1 : !codec.strided<i32>
// CHECK-NEXT:    codec.channels %[[REFS]], %[[MIN]], %[[BITS]], %[[PACKED]] : !codec.per_chunk<i32>, !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
codec.scheme @quantity : i32 chunk 1024 {
^bb0(%column: !codec.strided<i32>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i32>
  %min, %bits, %packed = codec.bitpack %deltas node 1 : !codec.strided<i32>
  codec.channels %references, %min, %bits, %packed
      : !codec.per_chunk<i32>, !codec.per_chunk<i32>, !codec.per_chunk<i8>, !codec.words
}

// A strided channel.
// CHECK-LABEL: codec.scheme @deltas : i64 chunk 1024 {
// CHECK:         %[[REFS:.*]], %[[DELTAS:.*]] = codec.for %{{.*}} node 0 : !codec.strided<i64>
// CHECK-NEXT:    codec.channels %[[REFS]], %[[DELTAS]] : !codec.per_chunk<i64>, !codec.strided<i64>
codec.scheme @deltas : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %references, %deltas = codec.for %column node 0 : !codec.strided<i64>
  codec.channels %references, %deltas : !codec.per_chunk<i64>, !codec.strided<i64>
}

// CHECK-LABEL: codec.scheme @codes : i64 chunk 1024 {
// CHECK:         %[[CODES:.*]] = codec.zigzag %{{.*}} node 0 : !codec.strided<i64>
// CHECK-NEXT:    codec.channels %[[CODES]] : !codec.strided<i64>
codec.scheme @codes : i64 chunk 1024 {
^bb0(%column: !codec.strided<i64>):
  %codes = codec.zigzag %column node 0 : !codec.strided<i64>
  codec.channels %codes : !codec.strided<i64>
}
