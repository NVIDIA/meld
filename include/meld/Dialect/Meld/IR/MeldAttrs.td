//===- MeldAttrs.td - Attributes in the meld dialect -------*- tablegen -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDATTRS_TD
#define MELD_DIALECT_MELD_IR_MELDATTRS_TD

include "meld/Dialect/Meld/IR/MeldDialect.td"
include "meld/Dialect/Meld/IR/MeldEnums.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

// An enumeration reaches the IR as an attribute of the dialect, so that it
// is written as the keyword it was declared with rather than as the integer
// it happens to be stored as.
def Meld_CastFailureBehaviorAttr
    : EnumAttr<Meld_Dialect, Meld_CastFailureBehavior, "cast_failure"> {
  let assemblyFormat = "`<` $value `>`";
}

def Meld_AggregateInvocationAttr
    : EnumAttr<Meld_Dialect, Meld_AggregateInvocation, "invocation"> {
  let assemblyFormat = "`<` $value `>`";
}

#endif // MELD_DIALECT_MELD_IR_MELDATTRS_TD
