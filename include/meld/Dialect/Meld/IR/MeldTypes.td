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
  let summary = "a date, as a count of days from the epoch";
  let description = [{
    Substrait's `date`: days since 1970-01-01, with no time of day and no
    time zone.

    ```mlir
    !meld.date
    ```
  }];
}

def Meld_TimestampType : Meld_Type<"Timestamp", "timestamp"> {
  let summary = "a timestamp at a stated resolution, with no time zone";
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
// Fixed point
//===----------------------------------------------------------------------===//

def Meld_DecimalType : Meld_Type<"Decimal", "decimal"> {
  let summary = "a fixed-point number of so many digits, so many after the point";
  let description = [{
    Substrait's `decimal<P, S>`: a value of at most `precision` decimal
    digits, `scale` of them after the point, held as the integer it is
    times ten to the `scale`. `0.06` of `!meld.decimal<15, 2>` is held as 6.

    The integer is 32 bits wide up to 9 digits, 64 up to 18 and 128
    beyond, which is how Arrow and cuDF hold one, so that a column of them
    is read where it lies.

    ```mlir
    !meld.decimal<15, 2>
    ```
  }];

  let parameters = (ins "unsigned":$precision, "unsigned":$scale);
  let assemblyFormat = "`<` $precision `,` $scale `>`";
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// The most digits a 32-bit and a 64-bit decimal hold, and so the widest
    /// ones held in 32 and 64 bits.
    static constexpr unsigned maxPrecisionIn32Bits = 9;
    static constexpr unsigned maxPrecisionIn64Bits = 18;
    /// The most digits a decimal holds at all.
    static constexpr unsigned maxPrecision = 38;

    /// The width of the integer a value of `precision` digits is held as:
    /// 32, 64 or 128.
    static unsigned storageWidthFor(unsigned precision) {
      if (precision <= maxPrecisionIn32Bits)
        return 32;
      return precision <= maxPrecisionIn64Bits ? 64 : 128;
    }
    unsigned getStorageWidth() const { return storageWidthFor(getPrecision()); }

    /// The digits Substrait's `add`, `subtract` or `multiply`, `name`, of
    /// `operands` can come to, which may be more than a decimal holds; none
    /// for any other function. A result typed narrower can overflow.
    static std::optional<unsigned> exactPrecisionOf(::llvm::StringRef name,
                                                    ::llvm::ArrayRef<DecimalType> operands);
  }];
}

//===----------------------------------------------------------------------===//
// Strings
//===----------------------------------------------------------------------===//

def Meld_VarcharType : Meld_Type<"Varchar", "varchar"> {
  let summary = "a string of UTF-8 bytes, held as they are";
  let description = [{
    Substrait's `string`, and DuckDB's VARCHAR: a string of any length,
    stored as Arrow and cuDF store one. A column of them is its rows' bytes
    one after another, the 32-bit offset each row's bytes start at with one
    more after the last row's end, and the validity bitmap.

    A row's value is where its bytes are and how many there are, so that a
    substring is a narrower view of the same bytes and nothing is copied
    to read one.

    ```mlir
    !meld.varchar
    ```
  }];
}

def Meld_DictStringType : Meld_Type<"DictString", "dict_string"> {
  let summary = "a string stored as its code in a named dictionary";
  let description = [{
    A string held as the `i32` position of its value in a dictionary of the
    distinct ones, which is what makes grouping and joining on it compare
    integers.

    The domain names the dictionary the codes are drawn from, and nothing
    else about it: it is not a dictionary and does not carry one. Two
    columns of one domain give the same string the same code, so their
    codes compare directly; codes of different domains do not compare at
    all.

    ```mlir
    !meld.dict_string<"country">
    ```
  }];

  let parameters = (ins StringRefParameter<>:$domain);
  let assemblyFormat = "`<` $domain `>`";
  let genVerifyDecl = 1;
}

def Meld_StringType : Meld_Type<"String", "string"> {
  let summary = "a string constant, of a domain not yet decided";
  let description = [{
    A string as a query writes one: the text, and nothing else. A query's
    `'A'` says nothing about which strings it is one of, so there is
    nothing more to hold.

    What gives it a domain is the call comparing it against a
    `!meld.dict_string`; a lowering reads the domain off that call and the
    dictionary bound to it gives the code. Compared against a
    `!meld.varchar` instead, it is its bytes. Those are the places it may
    be used. A column holds codes or bytes and never this, so
    `!meld.string` is not a field type.

    ```mlir
    !meld.string
    ```
  }];
}

//===----------------------------------------------------------------------===//
// Nullability
//===----------------------------------------------------------------------===//

def Meld_NullableType : Meld_Type<"Nullable", "nullable"> {
  let summary = "a scalar type extended with NULL";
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
// Relations
//===----------------------------------------------------------------------===//
//
// There is no type for a row. An expression region takes one block argument
// per field of its input instead, so that a field reference is a use of
// argument i rather than an operation reading position i out of a row value.
// MLIR's parser cannot recover an operand's type from its definition, since
// forward references are legal, so a row-valued operand would have forced
// every field reference to spell the whole row type again.

def Meld_RelationType : Meld_Type<"Relation", "relation"> {
  let summary = "a relation's output fields, by position";
  let description = [{
    The type of a relational value: the fields a relation produces, in order.
    It says nothing about how many rows there are, how they are partitioned,
    or where they live; a backend's lowering decides that.

    ```mlir
    !meld.relation<!meld.nullable<f64>, f64, !meld.date>
    ```
  }];

  let parameters = (ins ArrayRefParameter<"::mlir::Type">:$fieldTypes);
  // Custom, because a relation with no fields cannot be parsed by the
  // generated format for an array parameter.
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// Constraints
//===----------------------------------------------------------------------===//

def Meld_ScalarType : Type<
    CPred<"::mlir::meld::isScalarType($_self)">,
    "a Meld scalar type", "::mlir::Type">;

def Meld_FieldType : Type<
    CPred<"::mlir::meld::isFieldType($_self)">,
    "a Meld scalar type, optionally nullable", "::mlir::Type">;

// A string constant is neither, which is what keeps it out of a relation:
// it may be written and it may be an argument, and that is all.

def Meld_LiteralType : AnyTypeOf<[Meld_ScalarType, Meld_StringType],
    "a Meld scalar type, or a string constant">;

def Meld_ArgumentType : AnyTypeOf<[Meld_FieldType, Meld_StringType],
    "a Meld scalar type, optionally nullable, or a string constant">;

#endif // MELD_DIALECT_MELD_IR_MELDTYPES_TD
