//===- meld-codec.cpp - Compiling a scheme's decoder -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Compiles a scheme's decoder through MeldDecoderCompiler and prints its
// entry, launch shape, parameters and PTX.
//
//===----------------------------------------------------------------------===//

#include "meld/Codec/DecoderCompiler.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

namespace {

llvm::cl::opt<std::string> inputFile(llvm::cl::Positional, llvm::cl::desc("<scheme file>"),
                                     llvm::cl::init("-"));

llvm::cl::opt<int> smArch("sm", llvm::cl::desc("Compute capability to compile for, as in 75"),
                          llvm::cl::init(75));

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM initLLVM(argc, argv);
  llvm::cl::ParseCommandLineOptions(argc, argv, "Meld codec compiler\n");

  auto file = llvm::MemoryBuffer::getFileOrSTDIN(inputFile);
  if (!file) {
    llvm::errs() << "cannot read " << inputFile << ": " << file.getError().message() << "\n";
    return 1;
  }

  std::string diagnostics;
  auto image = meld::codec::compileDecoder((*file)->getBuffer().str(), meld::codec::DecodeShape{},
                                           smArch, &diagnostics);
  if (!image) {
    llvm::errs() << diagnostics;
    return 1;
  }

  llvm::outs() << "// entry: " << image->entry << "\n"
               << "// block: " << image->blockThreads << " shared: " << image->sharedBytes
               << " chunks per block: " << image->chunksPerBlock << "\n";
  for (const auto &parameter : image->params) {
    llvm::outs() << "// parameter: ";
    switch (parameter.kind) {
    case meld::codec::KernelParameter::Kind::Channel:
      llvm::outs() << parameter.node << "." << parameter.field;
      break;
    case meld::codec::KernelParameter::Kind::Output:
      llvm::outs() << "output";
      break;
    case meld::codec::KernelParameter::Kind::RowCount:
      llvm::outs() << "rows";
      break;
    }
    llvm::outs() << "\n";
  }
  llvm::outs() << image->ptx;
  return 0;
}
