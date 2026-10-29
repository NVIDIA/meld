//===- meld-opt.cpp - Meld's optimiser driver -------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Parses, verifies, transforms and prints Meld's IR. Only the dialects Meld
// itself uses are registered, so that an unexpected dialect in an input file
// is an error rather than something that silently round-trips.
//
//===----------------------------------------------------------------------===//

#include "meld-builtin/Builtin.h"

#include "meld/Config.h"
#include "meld/Conversion/MeldToExecutionUnit.h"
#include "meld/Dialect/Codec/IR/CodecDialect.h"
#include "meld/Dialect/Meld/IR/MeldDialect.h"

#if MELD_ENABLE_NVPTX
#include "meld/Codec/Decoder.h"
#endif

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::meld::registerBuiltinLowering();

  mlir::DialectRegistry registry;
  // Schemes, which the columns a plan reads may be encoded with.
  registry.insert<mlir::meld::MeldDialect, mlir::meld::codec::CodecDialect>();
#if MELD_ENABLE_NVPTX
  // Schemes, and the dialects their decoders are built in.
  mlir::meld::codec::registerDecoderDialects(registry);
  mlir::registerPass([] { return mlir::meld::codec::createCodecToDecoderPass(); });
#endif

  // The dialects Meld lowers into. They are registered so that the result of
  // a lowering can be printed and parsed back, not because a hand-written
  // plan would contain them.
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect, mlir::scf::SCFDialect,
                  mlir::LLVM::LLVMDialect>();

  // Match the compilation pipelines register.
  mlir::func::registerInlinerExtension(registry);
  mlir::LLVM::registerInlinerInterface(registry);
  mlir::NVVM::registerInlinerInterface(registry);

  // MLIR's own passes, so that what the compile pipelines run can be run
  // here too: the lowering emits calls that inlining is meant to remove,
  // and a test has no other way to see it happen.
  mlir::registerTransformsPasses();
  mlir::registerPass([] { return mlir::meld::createConvertMeldToExecutionUnitPass(); });

  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Meld optimiser driver\n", registry));
}
