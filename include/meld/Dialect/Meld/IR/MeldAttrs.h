//===- MeldAttrs.h - Attributes in the meld dialect -------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDATTRS_H
#define MELD_DIALECT_MELD_IR_MELDATTRS_H

#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Dialect/Meld/IR/MeldEnums.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"

#define GET_ATTRDEF_CLASSES
#include "meld/Dialect/Meld/IR/MeldAttrs.h.inc"

#endif // MELD_DIALECT_MELD_IR_MELDATTRS_H
