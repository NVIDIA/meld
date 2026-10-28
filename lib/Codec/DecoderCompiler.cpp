//===- DecoderCompiler.cpp - Compiling decoders for an engine ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Codec/DecoderCompiler.h"

#include "meld/Codec/Decoder.h"
#include "meld/Dialect/Codec/IR/CodecOps.h"
#include "meld/Target/Nvptx.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/Config/llvm-config.h"
#include "llvm/Support/raw_ostream.h"

#include "CodecIdentity.inc"

namespace mc = mlir::meld::codec;

namespace {

std::vector<meld::codec::KernelParameter> parametersOf(mlir::func::FuncOp decoder) {
  std::vector<meld::codec::KernelParameter> parameters;
  for (unsigned index = 0, count = decoder.getNumArguments(); index < count; ++index) {
    meld::codec::KernelParameter parameter;
    if (decoder.getArgAttr(index, mc::outputAttrName)) {
      parameter.kind = meld::codec::KernelParameter::Kind::Output;
    } else if (decoder.getArgAttr(index, mc::rowsAttrName)) {
      parameter.kind = meld::codec::KernelParameter::Kind::RowCount;
    } else {
      parameter.node = static_cast<int>(
          decoder.getArgAttrOfType<mlir::IntegerAttr>(index, mc::nodeAttrName).getInt());
      parameter.field =
          decoder.getArgAttrOfType<mlir::StringAttr>(index, mc::fieldAttrName).getValue().str();
    }
    parameters.push_back(std::move(parameter));
  }
  return parameters;
}

/// Builds and describes the decoder of `scheme`, and compiles it unless
/// `smArch` is zero.
std::optional<meld::codec::KernelImage> makeDecoder(std::string_view scheme,
                                                    meld::codec::DecodeShape shape, int smArch,
                                                    std::string *diagnostics) {
  using meld::codec::DecodeShape;
  using meld::codec::KernelImage;
  std::string said;
  llvm::raw_string_ostream sayStream(said);
  auto fail = [&]() -> std::optional<KernelImage> {
    if (diagnostics)
      *diagnostics = said;
    return std::nullopt;
  };

  if (shape.rows != DecodeShape::Rows::All || shape.action != DecodeShape::Action::Store) {
    sayStream << "only the plain decoder, every row stored, is compiled so far";
    return fail();
  }

  mlir::DialectRegistry registry;
  mc::registerDecoderDialects(registry);
  mlir::meld::registerNvptxTranslations(registry);
  // A context per call keeps this thread-safe; a compile is milliseconds.
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &diagnostic) {
    sayStream << diagnostic.getLocation() << ": " << diagnostic << "\n";
    return mlir::success();
  });

  auto module = mlir::parseSourceString<mlir::ModuleOp>(
      llvm::StringRef(scheme.data(), scheme.size()), &context);
  if (!module)
    return fail();

  auto schemes = module->getOps<mc::SchemeOp>();
  if (std::distance(schemes.begin(), schemes.end()) != 1) {
    sayStream << "expected one codec.scheme";
    return fail();
  }
  mc::SchemeOp schemeOp = *schemes.begin();

  auto decoder = mc::buildDecoder(schemeOp);
  if (mlir::failed(decoder))
    return fail();
  KernelImage image;
  image.entry = decoder->getSymName().str();
  image.params = parametersOf(*decoder);
  image.blockThreads = mc::decoderBlockThreads;
  image.sharedBytes = 0;
  image.chunksPerBlock = 1;
  schemeOp.erase();
  if (smArch == 0)
    return image;

  mlir::PassManager passManager(&context);
  mc::buildDecoderLoweringPipeline(passManager);
  if (mlir::failed(passManager.run(*module)))
    return fail();

  auto ptx = mlir::meld::translateToPtx(*module, ("sm_" + llvm::Twine(smArch)).str(), 3);
  if (mlir::failed(ptx))
    return fail();
  image.ptx = std::move(*ptx);
  return image;
}

} // namespace

std::optional<meld::codec::KernelImage> meld::codec::compileDecoder(std::string_view scheme,
                                                                    DecodeShape shape, int smArch,
                                                                    std::string *diagnostics) {
  if (smArch <= 0) {
    if (diagnostics)
      *diagnostics = "no compute capability to compile for";
    return std::nullopt;
  }
  return makeDecoder(scheme, shape, smArch, diagnostics);
}

std::optional<meld::codec::KernelImage>
meld::codec::describeDecoder(std::string_view scheme, DecodeShape shape, std::string *diagnostics) {
  return makeDecoder(scheme, shape, /*smArch=*/0, diagnostics);
}

std::string_view meld::codec::compilerIdentity() {
  return "meld-codec " MELD_VERSION_STRING " " MELD_CODEC_SOURCE_DIGEST
         " (LLVM " LLVM_VERSION_STRING ")";
}
