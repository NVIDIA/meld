//===- MeldOps.td - Operations in the meld dialect ---------*- tablegen -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDOPS_TD
#define MELD_DIALECT_MELD_IR_MELDOPS_TD

include "meld/Dialect/Meld/IR/MeldDialect.td"
include "meld/Dialect/Meld/IR/MeldTypes.td"

include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

class Meld_Op<string mnemonic, list<Trait> traits = []>
    : Op<Meld_Dialect, mnemonic, traits>;

// Substrait states a plan's version as three unsigned numbers.
def Meld_VersionNumber : ConfinedAttr<I32Attr, [IntNonNegative]>;

//===----------------------------------------------------------------------===//
// meld.plan
//===----------------------------------------------------------------------===//

def Meld_PlanOp : Meld_Op<"plan", [
    IsolatedFromAbove, NoRegionArguments, NoTerminator, SingleBlock,
    SymbolTable]> {
  let summary = "A plan: its declarations, and later its roots";
  let description = [{
    Substrait's `Plan`. The body holds the plan's extension declarations, and
    will hold its roots once there is a relation to root.

    Substrait identifies a URN or a function by a numeric anchor. Here the
    declarations are symbols instead, so that a reference is checked by
    MLIR's symbol table rather than by hand, and anchors are assigned again
    on export.

    ```mlir
    meld.plan version "0.99.0" {
      meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
      meld.function @lt in @comparison "lt:fp64_fp64"
    }
    ```
  }];

  let arguments = (ins
    Meld_VersionNumber:$majorVersion,
    Meld_VersionNumber:$minorVersion,
    Meld_VersionNumber:$patchVersion);

  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    `version` custom<Version>($majorVersion, $minorVersion, $patchVersion)
    attr-dict-with-keyword $body
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// The block holding the plan's declarations and roots.
    ::mlir::Block &getBodyBlock() { return getBody().front(); }
  }];
}

//===----------------------------------------------------------------------===//
// Declarations
//===----------------------------------------------------------------------===//

def Meld_ExtensionUrnOp : Meld_Op<"extension_urn", [
    Symbol, HasParent<"PlanOp">]> {
  let summary = "Declare a function namespace, by its URN";
  let description = [{
    Substrait's `SimpleExtensionURN`. The URN names a namespace of functions:
    one of Substrait's own extension files, or a namespace Meld assigns, such
    as `urn:meld:cudf:ast` for cuDF's AST operators.

    ```mlir
    meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, StrAttr:$urn);

  let assemblyFormat = "$sym_name $urn attr-dict";

  let hasVerifier = 1;
}

def Meld_FunctionOp : Meld_Op<"function", [
    Symbol, HasParent<"PlanOp">,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Declare a function in a namespace";
  let description = [{
    Substrait's `ExtensionFunction`. `name` is the function key as Substrait
    writes it: the function's name, and for a compound key its argument
    signature after a colon.

    The dialect never resolves the key, and never rewrites it into an
    operation of its own. Each backend resolves functions in its own
    lowering, so that a call's identity is whatever the plan said it was.

    ```mlir
    meld.function @lt_date in @comparison "lt:date_date"
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    FlatSymbolRefAttr:$urn,
    StrAttr:$name);

  let assemblyFormat = "$sym_name `in` $urn $name attr-dict";

  let hasVerifier = 1;
}

#endif // MELD_DIALECT_MELD_IR_MELDOPS_TD
