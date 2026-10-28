// REQUIRES: nvptx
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
