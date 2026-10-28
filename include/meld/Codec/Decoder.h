//===- Decoder.h - Lowering a scheme to the kernel that reads it -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// A scheme's decoder: a GPU kernel with Simpatico's ABI (COMPRESSION.md §9),
//
//   (channels..., T *out, i64 rows)
//
// launched with one block of `decoderBlockThreads` lanes per chunk. Channels
// are ordered by node, and tagged with `codec.node` and `codec.field`.
// Only closed-form codecs decode so far, so each lane reads its rows alone.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CODEC_DECODER_H
#define MELD_CODEC_DECODER_H

#include "meld/Dialect/Codec/IR/CodecOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/StringRef.h"

#include <memory>

namespace mlir::meld::codec {

/// Lanes per block; a block decodes one chunk.
inline constexpr int decoderBlockThreads = 128;

/// Prefix of a decoder's symbol, before the scheme's name.
inline constexpr llvm::StringLiteral decoderPrefix = "meld_decode_";

/// Argument attributes naming a decoder's parameters.
inline constexpr llvm::StringLiteral nodeAttrName = "codec.node";
inline constexpr llvm::StringLiteral fieldAttrName = "codec.field";
inline constexpr llvm::StringLiteral outputAttrName = "codec.output";
inline constexpr llvm::StringLiteral rowsAttrName = "codec.rows";

/// Builds the decoder of `scheme` beside it, in the func, arith, scf, LLVM and
/// NVVM dialects.
FailureOr<func::FuncOp> buildDecoder(SchemeOp scheme);

/// Replaces every scheme in a module with its decoder.
std::unique_ptr<Pass> createCodecToDecoderPass();

/// Lowers decoders to the LLVM and NVVM dialects, marked as kernels, ready for
/// `translateToPtx`.
void buildDecoderLoweringPipeline(OpPassManager &passManager);

/// Registers the dialects decoders are built and lowered in.
void registerDecoderDialects(DialectRegistry &registry);

} // namespace mlir::meld::codec

#endif // MELD_CODEC_DECODER_H
