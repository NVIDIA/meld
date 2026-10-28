//===- Nvptx.h - Translating LLVM-dialect kernels to PTX --------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// LLVM dialect to PTX, shared by plans and codecs.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_TARGET_NVPTX_H
#define MELD_TARGET_NVPTX_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <string>

namespace mlir::meld {

/// Registers the translations to LLVM IR that `translateToPtx` needs.
void registerNvptxTranslations(DialectRegistry &registry);

/// Translates `module`, in the LLVM and NVVM dialects with its kernels marked,
/// to PTX for `architecture` (e.g. `sm_80`) at LLVM optimisation level
/// `optimise`.
FailureOr<std::string> translateToPtx(ModuleOp module, StringRef architecture, unsigned optimise);

} // namespace mlir::meld

#endif // MELD_TARGET_NVPTX_H
