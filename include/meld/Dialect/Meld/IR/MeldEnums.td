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

// Substrait's AggregationInvocation, without UNSPECIFIED, which stands for
// its default of ALL. Whether duplicate rows are counted changes the answer,
// so it is written rather than left to a default.
def Meld_AggregateInvocation : I32EnumAttr<"AggregateInvocation",
    "Which of a group's rows an aggregate function sees", [
  I32EnumAttrCase<"All", 0, "all">,
  I32EnumAttrCase<"Distinct", 1, "distinct">,
]> {
  let cppNamespace = "::mlir::meld";
  let genSpecializedAttr = 0;
}

// Substrait's SortDirection, without UNSPECIFIED and without CLUSTERED.
// The first does not say which order it wants; the second asks for equal
// rows to be next to each other and says nothing about where they go,
// which is not an order a reader can check an answer against.
//
// SQL writes the two choices apart, as ASC or DESC and then NULLS FIRST or
// NULLS LAST, and Substrait writes their four combinations as one value.
// The dialect follows Substrait, down to the numbers: a key's order is one
// thing decided once, and splitting it into two attributes would admit a
// direction with no null ordering beside it.
def Meld_SortDirection : I32EnumAttr<"SortDirection",
    "The order a sort key puts rows in, and where it puts NULL", [
  I32EnumAttrCase<"AscNullsFirst", 1, "asc_nulls_first">,
  I32EnumAttrCase<"AscNullsLast", 2, "asc_nulls_last">,
  I32EnumAttrCase<"DescNullsFirst", 3, "desc_nulls_first">,
  I32EnumAttrCase<"DescNullsLast", 4, "desc_nulls_last">,
]> {
  let cppNamespace = "::mlir::meld";
  let genSpecializedAttr = 0;
}

// Substrait's JoinRel.JoinType, down to the numbers, for the joins that are
// not a filter over the pairs. An inner join is one, and is written as a
// `meld.cross_join` with a `meld.filter` above it.
def Meld_JoinKind : I32EnumAttr<"JoinKind",
    "Which rows a join answers with, beside the pairs its condition holds of", [
  I32EnumAttrCase<"Left", 3, "left">,
  I32EnumAttrCase<"LeftSemi", 5, "left_semi">,
  I32EnumAttrCase<"LeftAnti", 6, "left_anti">,
  I32EnumAttrCase<"LeftMark", 11, "left_mark">,
]> {
  let cppNamespace = "::mlir::meld";
  let genSpecializedAttr = 0;
}

#endif // MELD_DIALECT_MELD_IR_MELDENUMS_TD
