//===- CodecTypes.td - Types in the codec dialect ----------*- tablegen -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_CODEC_IR_CODECTYPES_TD
#define MELD_DIALECT_CODEC_IR_CODECTYPES_TD

include "meld/Dialect/Codec/IR/CodecDialect.td"

include "mlir/IR/AttrTypeBase.td"

class Codec_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Codec_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def Codec_StridedType : Codec_Type<"Strided", "strided"> {
  let summary = "a value per row, at a fixed stride";
  let description = [{
    A codec's input. Stored as a channel, chunk `c` starts at row `c` times
    the chunk size.
  }];

  let parameters = (ins "Type":$elementType);
  let assemblyFormat = "`<` $elementType `>`";
}

def Codec_CompactType : Codec_Type<"Compact", "compact"> {
  let summary = "unencoded values, with an offset per chunk";
  let description = [{
    A chunk's values, contiguous from its offset, so chunks need not be a
    chunk size apart. The per-chunk offsets are a separate buffer of the same
    channel.
  }];

  let parameters = (ins "Type":$elementType);
  let assemblyFormat = "`<` $elementType `>`";
}

#endif // MELD_DIALECT_CODEC_IR_CODECTYPES_TD
