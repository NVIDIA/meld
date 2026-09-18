//===- MeldTypes.td - Types in the meld dialect ------------*- tablegen -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDTYPES_TD
#define MELD_DIALECT_MELD_IR_MELDTYPES_TD

include "meld/Dialect/Meld/IR/MeldDialect.td"
include "meld/Dialect/Meld/IR/MeldEnums.td"

include "mlir/IR/AttrTypeBase.td"

class Meld_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Meld_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

//===----------------------------------------------------------------------===//
// Temporal types
//===----------------------------------------------------------------------===//
//
// Substrait's other scalar types are MLIR's builtin ones: `i1` for `boolean`,
// `i8` through `i64` for the integers, `f32` and `f64` for `fp32` and `fp64`.
// Only the temporal types need a definition here.

def Meld_DateType : Meld_Type<"Date", "date"> {
  let summary = "A date, as a count of days from the epoch";
  let description = [{
    Substrait's `date`: days since 1970-01-01, with no time of day and no
    time zone.

    ```mlir
    !meld.date
    ```
  }];
}

def Meld_TimestampType : Meld_Type<"Timestamp", "timestamp"> {
  let summary = "A timestamp at a stated resolution, with no time zone";
  let description = [{
    Substrait's `precision_timestamp`: an offset from 1970-01-01T00:00:00 at
    the stated resolution, with no time zone.

    ```mlir
    !meld.timestamp<us>
    ```
  }];

  let parameters = (ins EnumParameter<Meld_TimeUnit>:$unit);
  let assemblyFormat = "`<` $unit `>`";
}

//===----------------------------------------------------------------------===//
// Nullability
//===----------------------------------------------------------------------===//

def Meld_NullableType : Meld_Type<"Nullable", "nullable"> {
  let summary = "A scalar type extended with NULL";
  let description = [{
    Nullability is part of the type rather than a flag beside it, so that a
    function's signature fixes whether its arguments and result admit NULL,
    and a lowering cannot silently disagree with the plan about it.

    Only a scalar type can be made nullable: `!meld.nullable` does not nest,
    and does not apply to a row or a relation, whose nullability lives on the
    fields.

    ```mlir
    !meld.nullable<f64>
    ```
  }];

  let parameters = (ins "::mlir::Type":$valueType);
  let assemblyFormat = "`<` $valueType `>`";
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// Rows and relations
//===----------------------------------------------------------------------===//

def Meld_RowType : Meld_Type<"Row", "row"> {
  let summary = "One row, by field position";
  let description = [{
    The type of the block argument of an expression region: the row that a
    filter's condition, a projection's output expressions or a join's
    condition see. Fields are named by position, never by name, which is how
    Substrait's field references address them.

    ```mlir
    !meld.row<!meld.nullable<f64>, f64, !meld.date>
    ```
  }];

  let parameters = (ins ArrayRefParameter<"::mlir::Type">:$fieldTypes);
  // Custom, because a row with no fields cannot be parsed by the generated
  // format for an array parameter.
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def Meld_RelationType : Meld_Type<"Relation", "relation"> {
  let summary = "A relation's output fields, by position";
  let description = [{
    The type of a relational value: the fields a relation produces, in order.
    It says nothing about how many rows there are, how they are partitioned,
    or where they live; a backend's lowering decides that.

    ```mlir
    !meld.relation<!meld.nullable<f64>, f64, !meld.date>
    ```
  }];

  let parameters = (ins ArrayRefParameter<"::mlir::Type">:$fieldTypes);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

#endif // MELD_DIALECT_MELD_IR_MELDTYPES_TD
