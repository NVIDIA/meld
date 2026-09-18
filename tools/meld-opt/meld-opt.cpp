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

#include "meld/Dialect/Meld/IR/MeldDialect.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::meld::MeldDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Meld optimiser driver\n", registry));
}
