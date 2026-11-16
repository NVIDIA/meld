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
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/EnumAttr.td"

class Meld_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<Meld_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

//===----------------------------------------------------------------------===//
// Temporal values
//===----------------------------------------------------------------------===//

def Meld_DateAttr : Meld_Attr<"Date", "date", [TypedAttrInterface]> {
  let summary = "a date constant";
  let description = [{
    The value of a `meld.literal` of type `!meld.date`, held the way the
    type is: a count of days from 1970-01-01.

    ```mlir
    %from = meld.literal #meld.date<"1994-01-01">
    ```
  }];

  let parameters = (ins "int32_t":$days);
  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    /// `!meld.date`, which is the only type this attribute can have.
    ::mlir::Type getType() const;
  }];
}

//===----------------------------------------------------------------------===//
// Fixed point
//===----------------------------------------------------------------------===//

def Meld_DecimalAttr : Meld_Attr<"Decimal", "decimal", [TypedAttrInterface]> {
  let summary = "a fixed-point constant";
  let description = [{
    The value of a `meld.literal` of type `!meld.decimal<P, S>`, held the
    way the type is: the integer the value is times ten to the scale, as
    wide as the type keeps it.

    It is written as its precision and then the value, with exactly as
    many digits after the point as the scale, so that the type is read off
    the spelling and the value is never rounded to fit it.

    ```mlir
    %discount = meld.literal #meld.decimal<15, "0.06">
    %quantity = meld.literal #meld.decimal<15, "24.00">
    ```
  }];

  let parameters = (ins "::mlir::meld::DecimalType":$decimalType,
                        APIntParameter<"the value times ten to the scale">:$unscaled);
  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    /// The `!meld.decimal` the value is of.
    ::mlir::Type getType() const { return getDecimalType(); }
  }];
}

//===----------------------------------------------------------------------===//
// Dictionary-encoded strings
//===----------------------------------------------------------------------===//

def Meld_StringConstantAttr : Meld_Attr<"StringConstant", "string", [TypedAttrInterface]> {
  let summary = "a string constant";
  let description = [{
    The value of a `meld.literal` of type `!meld.string`: the text, held as
    the text and not as a code.

    Which code it stands for is two things away. The domain is the one of
    the column it is compared against, which the plan says and a lowering
    reads off the call; the code within that domain is whichever dictionary
    is bound to it when the plan is run, as a table name is bound to a file.
    A string the dictionary does not hold becomes `notInDictionary`, which
    equals no code, so a comparison against it finds nothing.

    ```mlir
    %algeria = meld.literal #meld.string<"ALGERIA">
    ```
  }];

  let parameters = (ins StringRefParameter<>:$value);
  let assemblyFormat = "`<` $value `>`";

  let extraClassDeclaration = [{
    /// `!meld.string`, which is the only type this attribute can have.
    ::mlir::Type getType() const;
  }];
}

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

def Meld_SortDirectionAttr
    : EnumAttr<Meld_Dialect, Meld_SortDirection, "sort_direction"> {
  let assemblyFormat = "`<` $value `>`";
}

def Meld_JoinKindAttr : EnumAttr<Meld_Dialect, Meld_JoinKind, "join_kind"> {
  let assemblyFormat = "`<` $value `>`";
}

// One direction per sort key, which is how a sort states the order it puts
// the rows in: the keys are compared in turn, and each is compared its own
// way.
def Meld_SortDirectionArrayAttr
    : TypedArrayAttrBase<Meld_SortDirectionAttr,
                         "sort direction array attribute">;

#endif // MELD_DIALECT_MELD_IR_MELDATTRS_TD
