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
