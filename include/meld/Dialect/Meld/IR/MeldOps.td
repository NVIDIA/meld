//===- MeldOps.td - Operations in the meld dialect ---------*- tablegen -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_DIALECT_MELD_IR_MELDOPS_TD
#define MELD_DIALECT_MELD_IR_MELDOPS_TD

include "meld/Dialect/Meld/IR/MeldAttrs.td"
include "meld/Dialect/Meld/IR/MeldDialect.td"
include "meld/Dialect/Meld/IR/MeldTypes.td"

include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class Meld_Op<string mnemonic, list<Trait> traits = []>
    : Op<Meld_Dialect, mnemonic, traits>;

// Substrait states a plan's version as three unsigned numbers.
def Meld_VersionNumber : ConfinedAttr<I32Attr, [IntNonNegative]>;

// A number of rows, held in an `i64` and read back as a signed one. The
// width is Substrait's; reading it signed is what makes a count of `-1`,
// which is Substrait's "every row", that rather than the largest number
// of rows there is.
class Meld_RowCount<list<AttrConstraint> constraints>
    : ConfinedAttr<I64Attr, constraints> {
  let returnType = "int64_t";
  let convertFromStorage = "$_self.getValue().getSExtValue()";
}

//===----------------------------------------------------------------------===//
// meld.plan
//===----------------------------------------------------------------------===//

def Meld_PlanOp : Meld_Op<"plan", [
    IsolatedFromAbove, NoRegionArguments, NoTerminator, SingleBlock,
    SymbolTable]> {
  let summary = "a plan: its function declarations and its roots";
  let description = [{
    Substrait's `Plan`. The body holds the plan's extension declarations and
    its roots, and nothing else.

    Substrait identifies a URN or a function by a numeric anchor. Here the
    declarations are symbols instead, so that a reference is checked by
    MLIR's symbol table rather than by hand, and anchors are assigned again
    on export.

    ```mlir
    meld.plan version "0.99.0" {
      meld.extension_urn @comparison "extension:io.substrait:functions_comparison"
      meld.function @lt in @comparison "lt:fp64_fp64"
      meld.root names ["revenue"] { ... }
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
  let summary = "declare a function namespace, by its URN";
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
  let summary = "declare a function in a namespace";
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

//===----------------------------------------------------------------------===//
// meld.root
//===----------------------------------------------------------------------===//

def Meld_RootOp : Meld_Op<"root", [
    HasParent<"PlanOp">, NoRegionArguments,
    SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "a root relation, and the names of its output fields";
  let description = [{
    Substrait's `PlanRel.root`: a relation the plan produces, together with
    the names its fields are known by. The body yields exactly one relation,
    and `names` gives one name per field of it.

    ```mlir
    meld.root names ["revenue"] {
      %lineitem = meld.named_table ["tpch", "lineitem"] columns ["l_discount"]
          : !meld.relation<!meld.nullable<f64>>
      meld.yield %lineitem : !meld.relation<!meld.nullable<f64>>
    }
    ```
  }];

  let arguments = (ins StrArrayAttr:$names);

  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = "`names` $names attr-dict-with-keyword $body";

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// The relation this root produces, or null if the body does not yield
    /// exactly one relation. Only meaningful on a verified operation.
    ::mlir::meld::RelationType getRelationType();
  }];
}

//===----------------------------------------------------------------------===//
// meld.named_table
//===----------------------------------------------------------------------===//

def Meld_NamedTableOp : Meld_Op<"named_table"> {
  let summary = "read named columns of a named table";
  let description = [{
    Substrait's `ReadRel` over a `NamedTable`. The scan is logical: it names
    the table and the columns wanted, and the result type gives those
    columns' types. It says nothing about which connector serves the table,
    how it is split, or where the data lands; a backend's lowering attaches
    all of that.

    `table` is the table's name, in as many parts as the catalog needs, and
    `columns` names the columns read, which stand for Substrait's
    `base_schema` together with its projection.

    ```mlir
    %lineitem = meld.named_table ["tpch", "lineitem"]
        columns ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"]
        : !meld.relation<!meld.nullable<f64>, f64, !meld.nullable<f64>,
                         !meld.date>
    ```

    Filters pushed into the scan are not in the dialect yet; they arrive with
    the expression operations.

    Alone among the relational operations this one is not `Pure`, which
    would say that two scans of the same table reading the same columns may
    be replaced by one. They may not: a root names its inputs by where they
    stand among its scans, so merging two leaves one scan standing in two
    places, which `meld.root` refuses. The relations are equal and the scans
    are still not interchangeable, and withholding the trait is what keeps
    CSE from acting on the first and ignoring the second.
  }];

  let arguments = (ins StrArrayAttr:$table, StrArrayAttr:$columns);

  let results = (outs Meld_RelationType:$result);

  // Qualified, so that the result prints as `!meld.relation<...>` rather than
  // with the mnemonic stripped because the constraint names one type.
  let assemblyFormat = [{
    $table `columns` $columns attr-dict `:` qualified(type($result))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// meld.filter
//===----------------------------------------------------------------------===//

def Meld_FilterOp : Meld_Op<"filter", [
    Pure, SameOperandsAndResultType,
    SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "the rows whose condition holds";
  let description = [{
    Substrait's `FilterRel`. The region's block takes one argument per field
    of the input and yields the condition. A row is kept when the condition
    is true, so a NULL condition drops the row.

    The input's type is not written after the region: it is the relation of
    the block argument types, which are already there. The result type is the
    input type, because a filter drops rows and not fields.

    ```mlir
    %selected = meld.filter %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64,
         %discount: !meld.nullable<f64>, %ship: !meld.date):
      %keep = meld.call @and(%quantity, %ship) : !meld.nullable<i1>
      meld.yield %keep : !meld.nullable<i1>
    }
    ```
  }];

  let arguments = (ins Meld_RelationType:$input);

  let results = (outs Meld_RelationType:$result);

  let regions = (region SizedRegion<1>:$condition);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// meld.project
//===----------------------------------------------------------------------===//

def Meld_ProjectOp : Meld_Op<"project", [
    Pure, SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "the output row, from expressions over the input";
  let description = [{
    Substrait's `ProjectRel`. The region's block takes one argument per field
    of the input and yields the whole output row, one value per field of the
    result.

    Substrait's `ProjectRel` appends its expressions to the input's fields and
    then selects among them with an `emit` mapping. Here the region yields the
    output directly, so an `emit` mapping folds into the project that
    precedes it and there is no second place for a field's position to be
    decided.

    The input's type comes from the block arguments, as in `meld.filter`; the
    result type is written, because it is not implied by anything else.

    ```mlir
    %revenue = meld.project %selected {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64,
         %discount: !meld.nullable<f64>, %ship: !meld.date):
      %product = meld.call @multiply(%price, %discount) : !meld.nullable<f64>
      meld.yield %product : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>
    ```
  }];

  let arguments = (ins Meld_RelationType:$input);

  let results = (outs Meld_RelationType:$result);

  let regions = (region SizedRegion<1>:$expressions);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// Which field of the input each field of the result is, when the
    /// project only chooses among them: reordering, dropping and repeating
    /// fields, and computing none. Nothing when any field is computed.
    ///
    /// This is the half of a project that computes nothing: it decides
    /// where a value goes and never what it is. What that is worth is the
    /// backend's to say — it is free where a column can be put in another
    /// place without moving it — and asking is how a backend finds out
    /// whether a project is only this.
    ::std::optional<::llvm::SmallVector<unsigned>> getChosenFields();
  }];
}

//===----------------------------------------------------------------------===//
// meld.cross_join
//===----------------------------------------------------------------------===//

def Meld_CrossJoinOp : Meld_Op<"cross_join", [
    Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "every pairing of a row of one relation with a row of another";
  let description = [{
    Substrait's `CrossRel`. A row of the result is a row of `left` followed
    by a row of `right`, and there is one for each of the pairs the two
    relations make between them.

    This is the join with no condition, and so the one every other join
    narrows: an inner join is this with a `meld.filter` above it testing
    the condition, which is how a `JoinRel` of the inner type is imported.
    Writing it that way is what keeps a join's condition an ordinary
    expression over the pair's fields, rather than a second place
    expressions live. What a backend makes of the filter — reading an
    equality in it and building a hash table off that rather than pairing
    every row with every other — is the backend's to decide and changes
    nothing about what the plan said.

    The joins that answer for a row whatever its partners, which are not a
    filter over the pairs because a row dropped by one is still a row the
    answer has to account for, are `meld.join`.

    The result type is not written: it is the left's fields followed by
    the right's, which the operand types already say.

    ```mlir
    %pairs = meld.cross_join %orders, %customers
        : !meld.relation<i64, i64>, !meld.relation<i64, !meld.nullable<f64>>
    ```
  }];

  let arguments = (ins Meld_RelationType:$left, Meld_RelationType:$right);

  let results = (outs Meld_RelationType:$result);

  // Qualified for the reason a scan's result type is: the constraint names
  // one type, so the mnemonic would otherwise be stripped.
  let assemblyFormat = [{
    $left `,` $right attr-dict `:` qualified(type($left)) `,` qualified(type($right))
  }];
}

//===----------------------------------------------------------------------===//
// meld.join
//===----------------------------------------------------------------------===//

def Meld_JoinOp : Meld_Op<"join", [
    Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>,
    SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "a row of the left for what the right's rows make of it";
  let description = [{
    Substrait's `JoinRel`, of the kinds that are not a filter over the
    pairs. The region's block takes the left's fields and then the right's,
    as a filter above a `meld.cross_join` does, and yields the condition of
    a pair. A pair is a match where the condition is true.

    What a row of the left answers with is the kind's to say:

    - `left_semi`: the row, once, where it has a match.
    - `left_anti`: the row where it has none.
    - `left`: the row with each of its matches, and with NULLs in place of
      the right's fields where it has none.
    - `left_mark`: the row once, with whether it has a match: true where it
      does, NULL where it does not but the condition is NULL of a pair, and
      false otherwise. That is how `x IN (...)` answers, NULLs and all.

    The result type is not written: it is the left's fields, followed by the
    right's made nullable for `left`, and by the nullable `i1` of the mark
    for `left_mark`.

    ```mlir
    %ordered = meld.join left_semi %customers, %orders {
    ^bb0(%custkey: i64, %orderkey: i64, %ordered_by: i64):
      %same = meld.call @equal(%custkey, %ordered_by) : (i64, i64) -> i1
      meld.yield %same : i1
    } : !meld.relation<i64>, !meld.relation<i64, i64>
    ```
  }];

  let arguments = (ins
    Meld_JoinKindAttr:$kind, Meld_RelationType:$left, Meld_RelationType:$right);

  let results = (outs Meld_RelationType:$result);

  let regions = (region SizedRegion<1>:$condition);

  let assemblyFormat = [{
    custom<JoinKind>($kind) $left `,` $right attr-dict-with-keyword $condition
    `:` qualified(type($left)) `,` qualified(type($right))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Literals
//===----------------------------------------------------------------------===//
//
// Substrait's `Literal` is a oneof whose arms include `null`, so a literal
// value and a typed NULL are separate operations here. Folding them into one
// would leave an operation whose meaning turns on whether an optional
// attribute is set.

def Meld_LiteralOp : Meld_Op<"literal", [
    Pure, AllTypesMatch<["value", "result"]>]> {
  let summary = "a literal value";
  let description = [{
    Substrait's `Literal`, other than its `null` arm. The value carries its
    own type, which is the operation's result type.

    A literal is never of a nullable type: a non-null literal of type
    `!meld.nullable<T>` means exactly what the same literal of type `T`
    means, and admitting both would give one value two spellings. Substrait's
    nullability flag on a literal is therefore dropped on import and written
    as false on export.

    Most values are a builtin attribute, since most of Substrait's types map
    over builtin MLIR ones. A date is not: it is `#meld.date`, which the
    dialect defines for exactly this, as is `#meld.decimal` for a decimal.
    Nor is a string: it is `#meld.string`, which is of no domain until the
    call comparing it against a column gives it one.

    ```mlir
    %three = meld.literal 3 : i64
    %low = meld.literal 5.000000e-02 : f64
    %yes = meld.literal true
    %from = meld.literal #meld.date<"1994-01-01">
    %discount = meld.literal #meld.decimal<15, "0.06">
    %algeria = meld.literal #meld.string<"ALGERIA">
    ```
  }];

  let arguments = (ins TypedAttrInterface:$value);

  let results = (outs Meld_LiteralType:$result);

  let assemblyFormat = "attr-dict $value";
}

def Meld_NullOp : Meld_Op<"null", [Pure]> {
  let summary = "NULL, at a stated type";
  let description = [{
    The `null` arm of Substrait's `Literal`. The result is of a nullable
    type, since that is the only type NULL inhabits.

    ```mlir
    %missing = meld.null : !meld.nullable<f64>
    ```
  }];

  let results = (outs Meld_NullableType:$result);

  let assemblyFormat = "attr-dict `:` qualified(type($result))";
}

//===----------------------------------------------------------------------===//
// meld.call
//===----------------------------------------------------------------------===//

def Meld_CallOp : Meld_Op<"call", [
    Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "a scalar function call";
  let description = [{
    Substrait's `ScalarFunction`. The callee names a `meld.function`, which
    holds the function key and whose URN names the namespace it belongs to.

    The dialect never resolves the callee, never rewrites a call into an
    operation of its own, and never infers anything from the key. Each
    backend resolves functions in its own lowering, which is what lets a
    namespace outside Substrait's, such as cuDF's AST operators under
    `urn:meld:cudf:ast`, pass through unchanged.

    `options` are Substrait's function options: a name, and the preferences
    for it in the order they should be tried. cuDF's extra arguments to
    `ast::jit::operation`, `error_policy` and `target_scale`, arrive as
    options of exactly this shape.

    Argument types are written, because MLIR's parser cannot recover an
    operand's type from its definition and the dialect will not read the
    function key to find out.

    An argument may be a `!meld.string`, which is a string of whichever
    domain a `!meld.dict_string` argument beside it holds the codes of.
    Whether the function is one that can be asked is not checked here,
    since that would be reading the key; a lowering refuses what it cannot
    compute.

    ```mlir
    %after = meld.call @gte_date(%ship, %from) : (!meld.date, !meld.date) -> i1
    %doubled = meld.call @mul_overflow(%b, %two) options {
        error_policy = ["NULLIFY"]} : (!meld.nullable<i64>, i64)
        -> !meld.nullable<i64>
    ```

    An enum argument, one of the choices the function's definition lists,
    is written as a bare keyword where it stands among the arguments. It is
    not a value and has no type, so the operands and the functional type
    are of the value arguments alone:

    ```mlir
    %year = meld.call @extract(YEAR, %date) : (!meld.date) -> i64
    ```

    Substrait's type arguments are not in the dialect yet.
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    Variadic<Meld_ArgumentType>:$arguments,
    OptionalAttr<DenseI32ArrayAttr>:$enumPositions,
    OptionalAttr<StrArrayAttr>:$enumValues,
    OptionalAttr<DictionaryAttr>:$options);

  let results = (outs Meld_FieldType:$result);

  let assemblyFormat = [{
    $callee `` custom<CallArguments>($arguments, $enumPositions, $enumValues)
    (`options` $options^)? attr-dict `:` functional-type($arguments, $result)
  }];

  let extraClassDeclaration = [{
    /// The enum argument at `position` among all of the call's arguments,
    /// or nothing when the argument there is a value.
    std::optional<StringRef> getEnumArgument(unsigned position);
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// meld.cast
//===----------------------------------------------------------------------===//

def Meld_CastOp : Meld_Op<"cast", [Pure]> {
  let summary = "a conversion between field types";
  let description = [{
    Substrait's `Cast`, with the failure behaviour it insists on: a value the
    conversion cannot represent either raises an error or becomes NULL.

    Two things follow from that, and are checked:

    * `return_null` needs somewhere to put the NULL it returns, so the result
      of such a cast is nullable.
    * an input that may be NULL yields NULL, which is not a failure and not
      governed by the failure behaviour, so the result of a cast from a
      nullable type is nullable too.

    A cast to the type the value already has says nothing, and the dialect
    does not carry it.

    ```mlir
    %price = meld.cast %amount : i64 to !meld.nullable<f64> failure return_null
    %exact = meld.cast %reading : !meld.nullable<f64> to !meld.nullable<i64>
        failure error
    ```
  }];

  let arguments = (ins
    Meld_FieldType:$input,
    Meld_CastFailureBehaviorAttr:$failure);

  let results = (outs Meld_FieldType:$result);

  // The behaviour is written as the bare keyword, not as the attribute's
  // standalone spelling, which would repeat the operation's own name.
  let assemblyFormat = [{
    $input attr-dict `:` type($input) `to` type($result)
    `failure` custom<CastFailureBehavior>($failure)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// meld.measure
//===----------------------------------------------------------------------===//

def Meld_MeasureOp : Meld_Op<"measure", [
    Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "an aggregate function call";
  let description = [{
    Substrait's `AggregateFunction`. The callee names a `meld.function` and
    is left unresolved, exactly as `meld.call`'s is, and `options` carry the
    same preference lists.

    The invocation says which of a group's rows the function sees, and is
    always written. Substrait's default, `UNSPECIFIED`, means `ALL`, but
    whether duplicates are counted changes the answer, and a reader should
    not have to know the default to know which answer this is.

    A measure may only stand directly in the `measures` region of a
    `meld.aggregate`, and its arguments may not themselves be measures: an
    aggregate of an aggregate is a second aggregation, which is a second
    `meld.aggregate`.

    ```mlir
    %revenue = meld.measure all @sum(%value)
        : (!meld.nullable<f64>) -> !meld.nullable<f64>
    %customers = meld.measure distinct @count(%custkey) : (i64) -> i64
    ```
  }];

  let arguments = (ins
    Meld_AggregateInvocationAttr:$invocation,
    FlatSymbolRefAttr:$callee,
    Variadic<Meld_FieldType>:$arguments,
    OptionalAttr<DictionaryAttr>:$options);

  let results = (outs Meld_FieldType:$result);

  let assemblyFormat = [{
    custom<AggregateInvocation>($invocation) $callee `(` $arguments `)`
    (`options` $options^)? attr-dict `:` functional-type($arguments, $result)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// meld.aggregate
//===----------------------------------------------------------------------===//

def Meld_AggregateOp : Meld_Op<"aggregate", [
    Pure, SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "the grouping keys and measures of one grouping set";
  let description = [{
    Substrait's `AggregateRel`, for a single grouping set. Both regions take
    one argument per field of the input, as a filter's and a project's do.
    The `keys` region yields the expressions rows are grouped by, and the
    `measures` region yields one `meld.measure` result per measure.

    The output is the keys followed by the measures, which is the order
    Substrait emits them in. The result type is written, as a project's is,
    because reading it off the two regions means splicing them together.

    Grouping sets, and the partial and final phases of a distributed
    aggregation, are not in the dialect yet; one `meld.aggregate` is one
    grouping set, computed in one go.

    ```mlir
    %total = meld.aggregate %revenue keys {
    ^bb0(%value: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%value: !meld.nullable<f64>):
      %sum = meld.measure all @sum(%value)
          : (!meld.nullable<f64>) -> !meld.nullable<f64>
      meld.yield %sum : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>
    ```
  }];

  let arguments = (ins Meld_RelationType:$input);

  let results = (outs Meld_RelationType:$result);

  let regions = (region SizedRegion<1>:$keys, SizedRegion<1>:$measures);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// meld.sort
//===----------------------------------------------------------------------===//

def Meld_SortOp : Meld_Op<"sort", [
    Pure, SameOperandsAndResultType,
    SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "the rows, in the order the keys put them in";
  let description = [{
    Substrait's `SortRel`. The region's block takes one argument per field
    of the input, as a filter's does, and yields the keys the rows are put
    in order by, outermost first. `directions` gives one direction per
    key, each saying both which way that key orders and where it puts
    NULL.

    A sort rearranges rows and neither drops nor computes one, so its
    result is its input, and the input's type is read off the block
    arguments rather than written again — both as in `meld.filter`.

    Rows no key tells apart may come out in any order relative to each
    other, which is what SQL says of them too. A plan that needs one order
    and not another says so with another key.

    ```mlir
    %ordered = meld.sort %lineitem {
    ^bb0(%quantity: !meld.nullable<f64>, %price: f64):
      meld.yield %price, %quantity : f64, !meld.nullable<f64>
    } directions [desc_nulls_last, asc_nulls_first]
    ```
  }];

  let arguments = (ins
    Meld_RelationType:$input,
    Meld_SortDirectionArrayAttr:$directions);

  let results = (outs Meld_RelationType:$result);

  let regions = (region SizedRegion<1>:$keys);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// Which field of the input each key is, when every key is one of
    /// them rather than an expression over them. Nothing when any key is
    /// computed.
    ///
    /// A sort is a pipeline breaker, so the rows a backend orders are
    /// ones it has already written: a key that is a field of them is a
    /// column it can order by, and a key worked out from them is a pass
    /// over rows that are no longer there to be read. Asking is how a
    /// backend finds out which of the two it was handed, and a plan whose
    /// keys are computed says so with a `meld.project` below the sort.
    ::std::optional<::llvm::SmallVector<unsigned>> getKeyFields();
  }];
}

//===----------------------------------------------------------------------===//
// meld.fetch
//===----------------------------------------------------------------------===//

def Meld_FetchOp : Meld_Op<"fetch", [Pure, SameOperandsAndResultType]> {
  let summary = "a window of the rows, by position";
  let description = [{
    Substrait's `FetchRel`: SQL's OFFSET and LIMIT. `offset` rows are
    skipped and the `count` after them are kept, which neither drops a
    field nor computes one, so the result is the input.

    A count of `all` keeps every row after the offset, and is Substrait's
    own `-1`. An offset with no count is OFFSET on its own, which SQL
    admits and which has no other spelling here.

    Which rows these are is the order its input is in, and nothing orders
    rows but a `meld.sort`. So a fetch below a sort takes a window of
    whatever order the rows arrived in, and a fetch above one takes a
    window of that sort's order — the two are different questions, and the
    one asked is the one the operations are nested in.

    ```mlir
    %page = meld.fetch %ordered offset 10 count 10
        : !meld.relation<!meld.nullable<f64>>
    %rest = meld.fetch %ordered offset 10 count all
        : !meld.relation<!meld.nullable<f64>>
    ```
  }];

  let arguments = (ins
    Meld_RelationType:$input,
    Meld_RowCount<[IntNonNegative]>:$offset,
    Meld_RowCount<[IntMinValue<-1>]>:$count);

  let results = (outs Meld_RelationType:$result);

  // Qualified, as a scan's result type is, and written because a fetch has
  // no region to read its input's schema off.
  let assemblyFormat = [{
    $input `offset` $offset `count` custom<FetchCount>($count) attr-dict
    `:` qualified(type($result))
  }];

  let extraClassDeclaration = [{
    /// The count that keeps every row after the offset, which is
    /// Substrait's own.
    static constexpr int64_t allRows = -1;

    /// Whether the fetch keeps every row after the offset.
    bool countsAllRows() { return getCount() == allRows; }
  }];
}

//===----------------------------------------------------------------------===//
// meld.if_then
//===----------------------------------------------------------------------===//

def Meld_IfThenOp : Meld_Op<"if_then", [
    Pure, NoRegionArguments, SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "the value of the first clause whose condition holds";
  let description = [{
    Substrait's `IfThen`. Each clause is two regions, a condition and the
    value to take when it holds, and a last region gives the value to take
    when none of them does.

    The arms are regions rather than operands so that only the clauses that
    are reached are evaluated. A later clause may divide by a value an
    earlier condition has just ruled out, which is the shape SQL's `CASE`
    takes and which operands would evaluate anyway.

    A condition may be NULL, and a NULL condition does not hold, so the next
    clause is tried. Every value arm yields the type of the operation
    exactly; where Substrait's arms disagree, the importer inserts the casts
    that reconcile them rather than leaving a backend to guess at one.

    Substrait may leave `else` out, which makes the result NULL when no
    condition holds. Here the arm is always written, and the importer
    supplies a `meld.null` for it, so that a reader need not know the rule
    to know what the operation produces.

    The result type is not written: it is the type the else arm yields.

    ```mlir
    %bucket = meld.if_then {
      %hot = meld.call @gt(%reading, %high) : (f64, f64) -> i1
      meld.yield %hot : i1
    } then {
      %two = meld.literal 2 : i64
      meld.yield %two : i64
    } else if {
      %warm = meld.call @gt(%reading, %low) : (f64, f64) -> i1
      meld.yield %warm : i1
    } then {
      %one = meld.literal 1 : i64
      meld.yield %one : i64
    } else {
      %zero = meld.literal 0 : i64
      meld.yield %zero : i64
    }
    ```
  }];

  let results = (outs Meld_FieldType:$result);

  // A condition and a value for each clause, and the else arm last, which is
  // what makes the count odd.
  let regions = (region VariadicRegion<SizedRegion<1>>:$arms);

  let extraClassDeclaration = [{
    /// The number of if/then clauses, which is at least one.
    unsigned getNumClauses() { return (getArms().size() - 1) / 2; }

    /// The region computing the condition of clause `clause`.
    Region &getCondition(unsigned clause) { return getArms()[2 * clause]; }

    /// The region computing the value of clause `clause`.
    Region &getValue(unsigned clause) { return getArms()[2 * clause + 1]; }

    /// The region computing the value taken when no condition holds.
    Region &getOtherwise() { return getArms().back(); }
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// meld.yield
//===----------------------------------------------------------------------===//

def Meld_YieldOp : Meld_Op<"yield", [Pure, ReturnLike, Terminator]> {
  let summary = "the result of a region";
  let description = [{
    Terminates a region of the dialect: the relation a root or a fragment
    produces, the condition a filter tests, or the row a projection builds.
    Some regions yield nothing, such as the grouping keys of an aggregate
    with no keys, so the operand list may be empty.

    What a region must yield is checked by the operation owning it, not here.

    ```mlir
    meld.yield %revenue : !meld.relation<!meld.nullable<f64>>
    meld.yield
    ```
  }];

  let arguments = (ins Variadic<AnyType>:$values);

  let assemblyFormat = "($values^ `:` type($values))? attr-dict";

  let builders = [OpBuilder<(ins), [{
    build($_builder, $_state, ::mlir::ValueRange());
  }]>];
}

#endif // MELD_DIALECT_MELD_IR_MELDOPS_TD
