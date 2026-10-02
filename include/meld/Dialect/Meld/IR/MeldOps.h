//===- MeldOps.h - Operations in the meld dialect ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDOPS_H
#define MELD_DIALECT_MELD_IR_MELDOPS_H

#include "meld/Dialect/Meld/IR/MeldAttrs.h"
#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Dialect/Meld/IR/MeldTypes.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "meld/Dialect/Meld/IR/MeldOps.h.inc"

namespace mlir::meld {

/// A root's answer read as an aggregation and a choice among its columns.
///
/// A projection above an aggregation is not a stage rows pass through:
/// the rows have been counted by the time it runs, and what it reads are
/// the keys and the measures. Where all it does with them is say which of
/// them the answer's columns are, and in what order, it decides where a
/// column goes and never what is in one — so it is work no backend has to
/// do, and this is how one asks.
struct AggregateAnswer {
  /// The aggregation the root ends in, or null when it ends in anything
  /// else — including a projection above an aggregation that computes a
  /// field rather than choosing one.
  AggregateOp aggregateOp;

  /// Which column of the aggregation each column of the answer is. Empty
  /// when the answer is the aggregation's columns as they stand, which is
  /// a root with nothing between the two.
  SmallVector<unsigned> columns;
};

/// Reads `rootOp`'s answer that way. Only meaningful on a verified
/// operation.
AggregateAnswer aggregateAnswerOf(RootOp rootOp);

} // namespace mlir::meld

#endif // MELD_DIALECT_MELD_IR_MELDOPS_H
