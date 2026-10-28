//===- DecoderCompiler.h - Compiling decoders for an engine -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Decoder kernels for an engine with compressed columns of its own
// (COMPRESSION.md §9.2). A first draft. This header uses no MLIR or LLVM
// types, and nothing throws.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_CODEC_DECODERCOMPILER_H
#define MELD_CODEC_DECODERCOMPILER_H

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace meld::codec {

/// One parameter of a compiled kernel, in launch order.
struct KernelParameter {
  enum class Kind {
    /// Pointer to channel `field` of codec `node`.
    Channel,
    /// Pointer to the decoded column.
    Output,
    /// Row count, as an i64.
    RowCount,
  };

  Kind kind = Kind::Channel;
  int node = -1;
  std::string field;
};

/// Which rows a decoder visits and what it does with each. Only every row,
/// stored, so far.
struct DecodeShape {
  enum class Rows { All };
  enum class Action { Store };

  Rows rows = Rows::All;
  Action action = Action::Store;
};

struct KernelImage {
  std::string ptx;
  std::string entry;
  /// In launch order.
  std::vector<KernelParameter> params;
  int blockThreads = 0;
  /// Dynamic shared memory per block.
  int sharedBytes = 0;
  /// The grid is the column's chunks divided by this.
  int chunksPerBlock = 1;
};

/// Compiles the decoder of `scheme`, the text of one `codec.scheme`, for
/// `sm_<smArch>`. On failure, returns nothing and sets `diagnostics`.
std::optional<KernelImage> compileDecoder(std::string_view scheme, DecodeShape shape, int smArch,
                                          std::string *diagnostics = nullptr);

/// `compileDecoder` without the PTX, and without compiling: enough to launch
/// a kernel the engine has cached.
std::optional<KernelImage> describeDecoder(std::string_view scheme, DecodeShape shape,
                                           std::string *diagnostics = nullptr);

/// Meld's version, a digest of the codec sources and the LLVM version: the
/// key under which a persistent cache may reuse kernels.
std::string_view compilerIdentity();

} // namespace meld::codec

#endif // MELD_CODEC_DECODERCOMPILER_H
