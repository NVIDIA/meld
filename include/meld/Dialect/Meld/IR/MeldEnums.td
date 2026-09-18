//===- MeldEnums.td - Enumerations in the meld dialect -----*- tablegen -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDENUMS_TD
#define MELD_DIALECT_MELD_IR_MELDENUMS_TD

include "mlir/IR/EnumAttr.td"

// The values are the number of fractional decimal digits the unit carries,
// which is how Substrait's PrecisionTimestamp states its precision.
def Meld_TimeUnit : I32EnumAttr<"TimeUnit",
    "The resolution of a temporal value", [
  I32EnumAttrCase<"Second", 0, "s">,
  I32EnumAttrCase<"Millisecond", 3, "ms">,
  I32EnumAttrCase<"Microsecond", 6, "us">,
  I32EnumAttrCase<"Nanosecond", 9, "ns">,
]> {
  let cppNamespace = "::mlir::meld";
}

// Substrait's FailureBehavior, without UNSPECIFIED: a cast that does not say
// what a failure does cannot be run without guessing.
def Meld_CastFailureBehavior : I32EnumAttr<"CastFailureBehavior",
    "What a cast does with a value it cannot convert", [
  I32EnumAttrCase<"Error", 0, "error">,
  I32EnumAttrCase<"ReturnNull", 1, "return_null">,
]> {
  let cppNamespace = "::mlir::meld";
  // The attribute is the dialect's own, defined in MeldAttrs.td, and not the
  // integer wrapper an enumeration generates by default.
  let genSpecializedAttr = 0;
}

#endif // MELD_DIALECT_MELD_IR_MELDENUMS_TD
