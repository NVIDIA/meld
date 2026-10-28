// REQUIRES: nvptx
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
