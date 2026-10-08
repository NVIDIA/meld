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
// Dictionary-encoded strings
//===----------------------------------------------------------------------===//

def Meld_DictStringAttr : Meld_Attr<"DictString", "dict_string", [TypedAttrInterface]> {
  let summary = "a string constant compared against dictionary codes";
  let description = [{
    The value of a `meld.literal` of type `!meld.dict_string`, held as the
    string rather than as the code of it: the code depends on which
    dictionary serves the domain, and the plan is written before one is
    bound. Resolving it is part of binding a plan to its data, as binding a
    table name to a file is.

    A string the dictionary does not hold resolves to `notInDictionary`,
    which equals no code, so a comparison against it finds nothing.

    ```mlir
    %algeria = meld.literal #meld.dict_string<"country", "ALGERIA">
    ```
  }];

  let parameters = (ins StringRefParameter<>:$domain, StringRefParameter<>:$value);
  let assemblyFormat = "`<` $domain `,` $value `>`";
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// `!meld.dict_string` of this attribute's domain, which is the only
    /// type it can have.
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

// One direction per sort key, which is how a sort states the order it puts
// the rows in: the keys are compared in turn, and each is compared its own
// way.
def Meld_SortDirectionArrayAttr
    : TypedArrayAttrBase<Meld_SortDirectionAttr,
                         "sort direction array attribute">;

#endif // MELD_DIALECT_MELD_IR_MELDATTRS_TD
