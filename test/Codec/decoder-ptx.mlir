// REQUIRES: nvptx
// RUN: split-file %s %t
// RUN: meld-codec %t/raw.mlir | FileCheck %s --check-prefix=RAW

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
