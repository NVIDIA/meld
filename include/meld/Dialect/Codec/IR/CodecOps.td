//===- CodecOps.td - Operations in the codec dialect -------*- tablegen -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_CODEC_IR_CODECOPS_TD
#define MELD_DIALECT_CODEC_IR_CODECOPS_TD

include "meld/Dialect/Codec/IR/CodecDialect.td"
include "meld/Dialect/Codec/IR/CodecTypes.td"

include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class Codec_Op<string mnemonic, list<Trait> traits = []>
    : Op<Codec_Dialect, mnemonic, traits>;

def Codec_SchemeOp : Codec_Op<"scheme", [Symbol, IsolatedFromAbove, SingleBlock]> {
  let summary = "the codecs a column was encoded with";
  let description = [{
    The body's argument is the column. Each codec's results feed one other
    codec or are listed by the terminating `codec.channels`. A codec's `node`
    number and a result's name identify a channel; schemes taken from
    Simpatico keep its numbering.

    ```mlir
    codec.scheme @data : i32 chunk 1024 {
    ^bb0(%column: !codec.strided<i32>):
      %data = codec.raw %column node 0 : !codec.strided<i32>
      codec.channels %data : !codec.compact<i32>
    }
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttr:$element_type,
    ConfinedAttr<I32Attr, [IntPositive]>:$chunk_size);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    $sym_name `:` $element_type `chunk` $chunk_size attr-dict-with-keyword $body
  }];

  let hasRegionVerifier = 1;

  let extraClassDeclaration = [{
    BlockArgument getColumn() { return getBody().front().getArgument(0); }
  }];
}

def Codec_ChannelsOp : Codec_Op<"channels", [
    Terminator, HasParent<"SchemeOp">, Pure]> {
  let summary = "the buffers a scheme stores";
  let description = [{
    Lists the codec results that are stored rather than encoded further.
  }];

  let arguments = (ins Variadic<AnyType>:$channels);
  let assemblyFormat = "($channels^ `:` type($channels))? attr-dict";
}

def Codec_CodecTrait : NativeOpTrait<"CodecTrait"> {
  let cppNamespace = "::mlir::meld::codec";
}

class Codec_CodecOp<string mnemonic, list<Trait> traits = []>
    : Codec_Op<mnemonic, !listconcat(traits, [
        Codec_CodecTrait, Pure, HasParent<"SchemeOp">, InferTypeOpAdaptor])> {
  let arguments = (ins Codec_StridedType:$input, ConfinedAttr<I32Attr, [IntNonNegative]>:$node);
  let assemblyFormat = "$input `node` $node attr-dict `:` qualified(type($input))";
}

def Codec_BitpackOp : Codec_CodecOp<"bitpack"> {
  let summary = "bit-packing of each chunk's offsets from its minimum";
  let description = [{
    Row `i` of chunk `c` is `chunk_min[c]` plus the `chunk_bits[c]` bits at
    bit `i * chunk_bits[c]` of the chunk's words. Zero bits means every row
    is the minimum.
  }];

  let results = (outs
    Codec_PerChunkType:$chunk_min,
    Codec_PerChunkType:$chunk_bits,
    Codec_WordsType:$packed);
}

def Codec_ForOp : Codec_CodecOp<"for"> {
  let summary = "frame of reference";
  let description = [{
    Row `i` of chunk `c` is `references[c]` plus row `i` of `deltas`.
  }];

  let results = (outs Codec_PerChunkType:$references, Codec_StridedType:$deltas);
}

def Codec_ZigzagOp : Codec_CodecOp<"zigzag"> {
  let summary = "zigzag encoding of signed values";
  let description = [{
    Maps 0, -1, 1, -2, ... to 0, 1, 2, 3, ...; row `i` is the inverse of row
    `i` of `zigzag`.
  }];

  let results = (outs Codec_StridedType:$zigzag);
}

def Codec_RawOp : Codec_CodecOp<"raw"> {
  let summary = "unencoded values";
  let description = [{
    Row `i` of chunk `c` is `data[offsets[c] + i]`.
  }];

  let results = (outs Codec_CompactType:$data);
}

#endif // MELD_DIALECT_CODEC_IR_CODECOPS_TD
