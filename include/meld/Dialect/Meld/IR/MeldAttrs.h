//===- MeldAttrs.h - Attributes in the meld dialect -------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDATTRS_H
#define MELD_DIALECT_MELD_IR_MELDATTRS_H

#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Dialect/Meld/IR/MeldEnums.h"
#include "meld/Dialect/Meld/IR/MeldTypes.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <optional>
#include <string>

#define GET_ATTRDEF_CLASSES
#include "meld/Dialect/Meld/IR/MeldAttrs.h.inc"

namespace mlir::meld {

/// The count of days from 1970-01-01 that `text` names, where `text` is a
/// date written as `YYYY-MM-DD`, its year signed before 1 BC and of more
/// digits past 9999, or nothing if it is not one.
std::optional<int32_t> daysFromIsoDate(llvm::StringRef text);

/// `days` from 1970-01-01, written as `daysFromIsoDate` reads it.
std::string isoDateFromDays(int32_t days);

} // namespace mlir::meld

#endif // MELD_DIALECT_MELD_IR_MELDATTRS_H
