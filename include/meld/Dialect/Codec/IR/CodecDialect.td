//===- CodecDialect.td - The codec dialect -----------------*- tablegen -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_CODEC_IR_CODECDIALECT_TD
#define MELD_DIALECT_CODEC_IR_CODECDIALECT_TD

include "mlir/IR/DialectBase.td"

def Codec_Dialect : Dialect {
  let name = "codec";
  let cppNamespace = "::mlir::meld::codec";

  let summary = "Compressed column layouts, as trees of codecs";

  let description = [{
    A scheme is the tree of integer codecs a column was encoded with, and the
    buffers (channels) they produce. Its decoder is lowered from it. See
    COMPRESSION.md.
  }];

  let useDefaultTypePrinterParser = 1;
  let hasOperationAttrVerify = 1;

  let extraClassDeclaration = [{
    void registerOps();
    void registerTypes();

    /// `{column = @scheme}` for each encoded column an operation reads.
    static constexpr ::llvm::StringLiteral getSchemesAttrName() { return "codec.schemes"; }
  }];
}

#endif // MELD_DIALECT_CODEC_IR_CODECDIALECT_TD
