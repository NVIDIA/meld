//===- SubstraitImporter.cpp - Substrait into the meld dialect -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meldsql/SubstraitImporter.h"

#include "SubstraitTypes.h"

#include "meld/Dialect/Meld/IR/MeldDialect.h"
#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Dialect/Meld/IR/MeldTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace mlir;
using namespace mlir::meld;

namespace {

//===----------------------------------------------------------------------===//
// Relations under import
//===----------------------------------------------------------------------===//

/// A relation that has been imported: the value, and which of its fields
/// each of the fields the plan goes on to count is.
///
/// The two are not the same because of Substrait's `emit`, which lets a
/// relation re-order and drop the fields it produces. The dialect has no
/// such thing on purpose — a project is where a field's position is
/// decided, and having a second place would make a reader check both. So
/// an `emit` is not an operation here; it is this mapping, applied
/// wherever a field is read, and realised as a project only if a root
/// still needs one.
struct Relation {
  /// The `!meld.relation` value, with the fields it actually has.
  Value value;

  /// Field `i` as the plan counts it is `emit[i]` of `value`.
  SmallVector<unsigned> emit;

  ArrayRef<Type> physicalTypes() const {
    return cast<RelationType>(value.getType()).getFieldTypes();
  }

  unsigned size() const { return emit.size(); }

  Type fieldType(unsigned field) const { return physicalTypes()[emit[field]]; }

  /// Whether the fields are the relation's own, in its own order, so that
  /// reading them needs nothing.
  bool isDirect() const {
    return emit.size() == physicalTypes().size() &&
           all_of(enumerate(emit), [](auto pair) { return pair.index() == pair.value(); });
  }
};

/// What a field reference in an expression resolves to: the block of the
/// region being built, whose arguments are the input's fields, and the
/// mapping from the field the plan names to the argument holding it.
struct Scope {
  Block *block;
  ArrayRef<unsigned> emit;

  unsigned size() const { return emit.size(); }
  Value field(unsigned index) const { return block->getArgument(emit[index]); }
};

//===----------------------------------------------------------------------===//
// Symbols
//===----------------------------------------------------------------------===//

/// A name for the URN `urn`, short enough to read: the file of functions
/// it names, without the path it is under, the extension it ends in, or
/// the `functions_` every one of Substrait's own begins with.
std::string shortNameOfUrn(StringRef urn) {
  StringRef name = urn;
  name = name.substr(name.find_last_of(":/") + 1);
  name.consume_back(".yaml");
  name.consume_front("functions_");
  return name.str();
}

/// `name` as an MLIR symbol: what is not a letter, a digit or an
/// underscore becomes one, and the underscores a function key with no
/// argument signature is left trailing are dropped.
std::string symbolNameOf(StringRef name) {
  std::string symbol;
  for (char character : name)
    symbol += isAlnum(character) ? character : '_';
  while (!symbol.empty() && symbol.back() == '_')
    symbol.pop_back();
  if (symbol.empty() || isDigit(symbol.front()))
    symbol.insert(symbol.begin(), '_');
  return symbol;
}

//===----------------------------------------------------------------------===//
// The importer
//===----------------------------------------------------------------------===//

class Importer {
public:
  Importer(MLIRContext &context, const meldsql::Catalog &catalog)
      : builder_(&context), catalog_(catalog), loc_(builder_.getUnknownLoc()) {}

  Expected<OwningOpRef<ModuleOp>> import(const json::Object &plan);

private:
  //===--------------------------------------------------------------------===//
  // Declarations
  //===--------------------------------------------------------------------===//

  Error declareExtensions(const json::Object &plan);
  FlatSymbolRefAttr take(int64_t anchor, const llvm::DenseMap<int64_t, StringAttr> &symbols) const;
  StringAttr uniqueSymbol(StringRef wanted);

  //===--------------------------------------------------------------------===//
  // Relations
  //===--------------------------------------------------------------------===//

  Error importRoot(const json::Object &root);
  Expected<Relation> importRel(const json::Object &rel);
  Expected<Relation> importRead(const json::Object &read);
  Expected<Relation> importFilter(const json::Object &filter);
  Expected<Relation> importProject(const json::Object &project);
  Expected<Relation> importAggregate(const json::Object &aggregate);
  Expected<Relation> importSort(const json::Object &sort);
  Expected<Relation> importFetch(const json::Object &fetch);
  Expected<Relation> importCross(const json::Object &cross);
  Expected<Relation> importJoin(const json::Object &join);

  /// The input of a relation that has one.
  Expected<Relation> importInput(const json::Object &rel, StringRef what);

  /// The pairing of the `left` and `right` of a relation that has two,
  /// whose fields are the left's and then the right's. Both Substrait
  /// relations Meld reads this way start here.
  Expected<Relation> importPairing(const json::Object &rel, StringRef what);

  /// `relation` with the `emit` of `rel` applied, which re-orders and
  /// drops among the fields it already has.
  Expected<Relation> applyEmit(Relation relation, const json::Object &rel);

  /// `relation` as a value whose own fields are the ones the plan counts,
  /// projecting if they are not already.
  Expected<Relation> realize(Relation relation);

  /// A block in `region` taking one argument per field `input` has, with
  /// the builder left inside it.
  Scope openRegion(Region &region, const Relation &input);

  //===--------------------------------------------------------------------===//
  // Expressions
  //===--------------------------------------------------------------------===//

  /// An expression of a row. `stringAllowed` says whether a string
  /// constant is one of the things it may turn out to be, which only a
  /// call's argument is.
  Expected<Value> importExpression(const json::Object &expression, const Scope &scope,
                                   bool stringAllowed = false);
  Expected<Value> importSelection(const json::Object &selection, const Scope &scope);
  Expected<Value> importLiteralExpression(const json::Object &literal);
  Expected<Value> importScalarFunction(const json::Object &call, const Scope &scope);
  Expected<Value> importCast(const json::Object &cast, const Scope &scope);
  Expected<Value> importIfThen(const json::Object &ifThen, const Scope &scope);

  /// The arguments of a call, which Substrait allows to be types and
  /// enumerations as well as values, and the dialect does not.
  Expected<SmallVector<Value>> importArguments(const json::Object &call, const Scope &scope);

  /// Substrait's function options, as the dictionary `meld.call` and
  /// `meld.measure` carry.
  Expected<DictionaryAttr> importOptions(const json::Object &call);

  OpBuilder builder_;
  const meldsql::Catalog &catalog_;
  Location loc_;

  llvm::DenseMap<int64_t, StringAttr> urnSymbols_;
  llvm::DenseMap<int64_t, StringAttr> functionSymbols_;
  llvm::StringSet<> takenSymbols_;
};

//===----------------------------------------------------------------------===//
// Small readers
//===----------------------------------------------------------------------===//

/// The strings of a JSON array, which protobuf leaves out when empty.
Expected<SmallVector<std::string>> readStrings(const json::Object &object, StringRef key,
                                               const Twine &what) {
  SmallVector<std::string> strings;
  const json::Array *array = object.getArray(key);
  if (!array)
    return strings;
  for (const json::Value &entry : *array) {
    std::optional<StringRef> text = entry.getAsString();
    if (!text)
      return meldsql::fail(what + ": '" + key + "' holds something that is not a string");
    strings.push_back(text->str());
  }
  return strings;
}

/// Substrait's `SortField.direction`, whose four values the dialect
/// numbers the same way because it took them from here.
Expected<SortDirection> readSortDirection(StringRef direction) {
  if (direction == "SORT_DIRECTION_ASC_NULLS_FIRST")
    return SortDirection::AscNullsFirst;
  if (direction == "SORT_DIRECTION_ASC_NULLS_LAST")
    return SortDirection::AscNullsLast;
  if (direction == "SORT_DIRECTION_DESC_NULLS_FIRST")
    return SortDirection::DescNullsFirst;
  if (direction == "SORT_DIRECTION_DESC_NULLS_LAST")
    return SortDirection::DescNullsLast;
  // CLUSTERED asks for equal rows to be next to each other and says
  // nothing about where they go, which is not an order an answer can be
  // checked against; UNSPECIFIED does not say which order it wants.
  return meldsql::fail("Meld has no sort direction for '" + direction + "'");
}

/// Substrait's `Cast.failure_behavior`. The dialect will not take
/// `UNSPECIFIED`, because a cast that does not say what a failure does
/// cannot be run without guessing, and SQL's own answer is that it
/// raises.
CastFailureBehavior readCastFailure(const json::Object &cast) {
  std::optional<StringRef> behavior = cast.getString("failureBehavior");
  if (behavior && *behavior == "FAILURE_BEHAVIOR_RETURN_NULL")
    return CastFailureBehavior::ReturnNull;
  return CastFailureBehavior::Error;
}

/// A count of rows, which newer Substrait writes as a literal expression
/// and older Substrait as a bare number.
Expected<int64_t> readRowCount(const json::Object &rel, StringRef field, int64_t absent) {
  if (const json::Value *bare = rel.get(field)) {
    std::optional<int64_t> count = meldsql::readInteger(*bare);
    if (!count)
      return meldsql::fail("'" + field + "' is not a number of rows");
    return *count;
  }

  const json::Object *expression = rel.getObject(field.str() + "Expr");
  if (!expression)
    return absent;
  const json::Object *literal = expression->getObject("literal");
  if (!literal)
    return meldsql::fail("a fetch whose '" + field + "' is worked out rather than written");
  const json::Value *value = literal->get("i64");
  std::optional<int64_t> count = value ? meldsql::readInteger(*value) : std::nullopt;
  if (!count)
    return meldsql::fail("a fetch whose '" + field + "' is not a 64-bit integer");
  return *count;
}

//===----------------------------------------------------------------------===//
// Declarations
//===----------------------------------------------------------------------===//

StringAttr Importer::uniqueSymbol(StringRef wanted) {
  std::string name = symbolNameOf(wanted);
  if (takenSymbols_.insert(name).second)
    return builder_.getStringAttr(name);
  for (unsigned suffix = 1;; ++suffix) {
    std::string candidate = name + "_" + utostr(suffix);
    if (takenSymbols_.insert(candidate).second)
      return builder_.getStringAttr(candidate);
  }
}

FlatSymbolRefAttr Importer::take(int64_t anchor,
                                 const llvm::DenseMap<int64_t, StringAttr> &symbols) const {
  auto found = symbols.find(anchor);
  if (found == symbols.end())
    return {};
  return FlatSymbolRefAttr::get(found->second);
}

Error Importer::declareExtensions(const json::Object &plan) {
  // Substrait called these URIs before it called them URNs, and a
  // producer may still be writing the older spelling.
  const json::Array *urns = plan.getArray("extensionUrns");
  StringRef anchorKey = "extensionUrnAnchor", urnKey = "urn";
  if (!urns) {
    urns = plan.getArray("extensionUris");
    anchorKey = "extensionUriAnchor";
    urnKey = "uri";
  }

  if (urns) {
    for (const json::Value &entry : *urns) {
      const json::Object *declaration = entry.getAsObject();
      if (!declaration)
        return meldsql::fail("an extension declaration that is not an object");
      std::optional<StringRef> urn = declaration->getString(urnKey);
      if (!urn)
        return meldsql::fail("an extension declaration with no " + urnKey);

      int64_t anchor = declaration->getInteger(anchorKey).value_or(0);
      StringAttr symbol = uniqueSymbol(shortNameOfUrn(*urn));
      builder_.create<ExtensionUrnOp>(loc_, symbol, builder_.getStringAttr(*urn));
      urnSymbols_[anchor] = symbol;
    }
  }

  const json::Array *extensions = plan.getArray("extensions");
  if (!extensions)
    return Error::success();

  for (const json::Value &entry : *extensions) {
    const json::Object *declaration = entry.getAsObject();
    if (!declaration)
      return meldsql::fail("an extension declaration that is not an object");

    // Types and type variations are declared in the same list, and a plan
    // Meld can run declares neither. Leaving them undeclared is what makes
    // the use of one, if there is one, the thing that is reported.
    const json::Object *function = declaration->getObject("extensionFunction");
    if (!function)
      continue;

    std::optional<StringRef> name = function->getString("name");
    if (!name)
      return meldsql::fail("a function declaration with no name");

    int64_t urnReference = function->getInteger("extensionUrnReference")
                               .value_or(function->getInteger("extensionUriReference").value_or(0));
    FlatSymbolRefAttr urn = take(urnReference, urnSymbols_);
    if (!urn)
      return meldsql::fail("the function '" + *name + "' is in namespace " + Twine(urnReference) +
                           ", which the plan does not declare");

    int64_t anchor = function->getInteger("functionAnchor").value_or(0);
    StringAttr symbol = uniqueSymbol(*name);
    builder_.create<FunctionOp>(loc_, symbol, urn, builder_.getStringAttr(*name));
    functionSymbols_[anchor] = symbol;
  }
  return Error::success();
}

//===----------------------------------------------------------------------===//
// Expressions
//===----------------------------------------------------------------------===//

Expected<Value> Importer::importSelection(const json::Object &selection, const Scope &scope) {
  // What a reference is rooted in: the row, a value computed elsewhere in
  // the expression, or a row of an enclosing query. Only the first is a
  // thing Meld can name, and it is also what a plan means when it says
  // nothing — DuckDB leaves the root out of the expressions a grouping
  // refers to, and there is no other row for them to have come from.
  if (selection.get("outerReference"))
    return meldsql::fail("a field reference rooted in an enclosing query, which Meld has "
                         "no correlated subquery to be inside of");
  if (selection.get("expression"))
    return meldsql::fail("a field reference into a computed value, which Meld has no "
                         "structured type to take a field of");

  const json::Object *direct = selection.getObject("directReference");
  if (!direct)
    return meldsql::fail("a field reference that is not direct");

  const json::Object *structField = direct->getObject("structField");
  if (!structField)
    return meldsql::fail("a reference to something other than a field of the row");
  if (structField->get("child"))
    return meldsql::fail("a reference into a nested value, which Meld has no type for");

  std::optional<unsigned> field = meldsql::readFieldIndex(*structField);
  if (!field)
    return meldsql::fail("a field reference that is not a field number");
  if (*field >= scope.size())
    return meldsql::fail("a reference to field " + Twine(*field) + " of a row of " +
                         Twine(scope.size()));
  return scope.field(*field);
}

Expected<Value> Importer::importLiteralExpression(const json::Object &literal) {
  if (meldsql::isNullLiteral(literal)) {
    const json::Object *type = literal.getObject("null");
    if (!type || type->empty())
      return meldsql::fail("a NULL literal the plan states no type for, and that nothing "
                           "around casts to one");
    Expected<Type> nullType = meldsql::importType(*type, builder_);
    if (!nullType)
      return nullType.takeError();
    // NULL inhabits the nullable types and no others, whatever the plan
    // says the literal's own nullability is.
    Expected<Type> nullable = meldsql::nullTypeOf(*nullType);
    if (!nullable)
      return nullable.takeError();
    return builder_.create<NullOp>(loc_, *nullable).getResult();
  }

  Expected<TypedAttr> value = meldsql::importLiteral(literal, builder_);
  if (!value)
    return value.takeError();
  return builder_.create<LiteralOp>(loc_, *value).getResult();
}

Expected<SmallVector<Value>> Importer::importArguments(const json::Object &call,
                                                       const Scope &scope) {
  SmallVector<Value> values;

  const json::Array *arguments = call.getArray("arguments");
  if (arguments) {
    for (const json::Value &entry : *arguments) {
      const json::Object *argument = entry.getAsObject();
      if (!argument)
        return meldsql::fail("a function argument that is not an object");
      const json::Object *value = argument->getObject("value");
      if (!value)
        return meldsql::fail("a function argument that is a type or an enumeration rather "
                             "than a value");
      Expected<Value> imported = importExpression(*value, scope, /*stringAllowed=*/true);
      if (!imported)
        return imported.takeError();
      values.push_back(*imported);
    }
    return values;
  }

  // Substrait's older spelling, which carries the expressions directly.
  const json::Array *legacy = call.getArray("args");
  if (!legacy)
    return values;
  for (const json::Value &entry : *legacy) {
    const json::Object *value = entry.getAsObject();
    if (!value)
      return meldsql::fail("a function argument that is not an object");
    Expected<Value> imported = importExpression(*value, scope, /*stringAllowed=*/true);
    if (!imported)
      return imported.takeError();
    values.push_back(*imported);
  }
  return values;
}

Expected<DictionaryAttr> Importer::importOptions(const json::Object &call) {
  const json::Array *options = call.getArray("options");
  if (!options)
    return DictionaryAttr();

  SmallVector<NamedAttribute> entries;
  for (const json::Value &entry : *options) {
    const json::Object *option = entry.getAsObject();
    if (!option)
      return meldsql::fail("a function option that is not an object");
    std::optional<StringRef> name = option->getString("name");
    if (!name)
      return meldsql::fail("a function option with no name");
    Expected<SmallVector<std::string>> preferences =
        readStrings(*option, "preference", "a function option");
    if (!preferences)
      return preferences.takeError();
    entries.emplace_back(builder_.getStringAttr(*name),
                         builder_.getStrArrayAttr(map_to_vector(
                             *preferences, [](const std::string &p) { return StringRef(p); })));
  }
  return builder_.getDictionaryAttr(entries);
}

Expected<Value> Importer::importScalarFunction(const json::Object &call, const Scope &scope) {
  int64_t reference = call.getInteger("functionReference").value_or(0);
  FlatSymbolRefAttr callee = take(reference, functionSymbols_);
  if (!callee)
    return meldsql::fail("a call of function " + Twine(reference) +
                         ", which the plan does not declare");

  const json::Object *outputType = call.getObject("outputType");
  if (!outputType)
    return meldsql::fail("a call of '" + callee.getValue() + "' with no result type");
  Expected<Type> resultType = meldsql::importType(*outputType, builder_);
  if (!resultType)
    return resultType.takeError();

  Expected<SmallVector<Value>> arguments = importArguments(call, scope);
  if (!arguments)
    return arguments.takeError();

  Expected<DictionaryAttr> options = importOptions(call);
  if (!options)
    return options.takeError();

  return builder_.create<CallOp>(loc_, *resultType, callee, *arguments, *options).getResult();
}

Expected<Value> Importer::importCast(const json::Object &cast, const Scope &scope) {
  const json::Object *typeObject = cast.getObject("type");
  if (!typeObject)
    return meldsql::fail("a cast with no type to cast to");
  Expected<Type> target = meldsql::importType(*typeObject, builder_);
  if (!target)
    return target.takeError();

  const json::Object *input = cast.getObject("input");
  if (!input)
    return meldsql::fail("a cast with nothing to cast");

  // A literal is written at the type the planner gave it and cast into
  // place, so converting it here is what keeps the plan to the types the
  // dialect has: a decimal has no other way of arriving as the `fp64`
  // the column it is compared against holds.
  if (const json::Object *literal = input->getObject("literal");
      literal && !meldsql::isNullLiteral(*literal)) {
    Expected<TypedAttr> folded = meldsql::importLiteralAs(*literal, *target, builder_);
    if (!folded)
      return folded.takeError();
    if (*folded)
      return builder_.create<LiteralOp>(loc_, *folded).getResult();
  }

  // A NULL the plan gives no type of its own, which the cast around it
  // supplies. Substrait's NULL carries a type, but a producer that is
  // going to cast it anyway has no reason to fill one in, and an unset
  // type is `{}` once it has been through protobuf's JSON encoding. A
  // `CASE` with no `ELSE` is written this way.
  if (const json::Object *literal = input->getObject("literal");
      literal && meldsql::isNullLiteral(*literal))
    if (const json::Object *untyped = literal->getObject("null"); untyped && untyped->empty()) {
      Expected<Type> nullable = meldsql::nullTypeOf(*target);
      if (!nullable)
        return nullable.takeError();
      return builder_.create<NullOp>(loc_, *nullable).getResult();
    }

  Expected<Value> value = importExpression(*input, scope);
  if (!value)
    return value.takeError();

  // A cast to the type the value already has says nothing, and the
  // dialect does not carry it.
  if (value->getType() == *target)
    return *value;

  return builder_
      .create<CastOp>(loc_, *target, *value,
                      CastFailureBehaviorAttr::get(builder_.getContext(), readCastFailure(cast)))
      .getResult();
}

Expected<Value> Importer::importIfThen(const json::Object &ifThen, const Scope &scope) {
  const json::Array *clauses = ifThen.getArray("ifs");
  if (!clauses || clauses->empty())
    return meldsql::fail("a conditional with no clauses");

  const json::Object *otherwise = ifThen.getObject("else");

  // A clause is a condition and a value, and the arm taken when no
  // condition holds comes last, which is what makes the count odd. The
  // result type is what the else arm turns out to yield, so the
  // operation is raised with a placeholder and told afterwards.
  OperationState state(loc_, IfThenOp::getOperationName());
  state.addTypes(builder_.getI1Type());
  for (unsigned arm = 0, arms = 2 * clauses->size() + 1; arm != arms; ++arm)
    state.addRegion();
  auto ifThenOp = cast<IfThenOp>(builder_.create(state));

  /// Builds one arm, and reports what it yielded.
  auto buildArm = [&](Region &region, const json::Object &expression) -> Expected<Value> {
    OpBuilder::InsertionGuard guard(builder_);
    // The arms take no arguments: a field reference in one is a use of
    // the enclosing region's argument, which is in scope here.
    builder_.createBlock(&region);
    Expected<Value> value = importExpression(expression, scope);
    if (!value)
      return value.takeError();
    builder_.create<YieldOp>(loc_, *value);
    return *value;
  };

  SmallVector<Value> values;
  for (auto [index, clause] : enumerate(*clauses)) {
    const json::Object *object = clause.getAsObject();
    const json::Object *condition = object ? object->getObject("if") : nullptr;
    const json::Object *value = object ? object->getObject("then") : nullptr;
    if (!condition || !value)
      return meldsql::fail("a conditional clause without both an 'if' and a 'then'");

    if (Expected<Value> built = buildArm(ifThenOp.getCondition(index), *condition); !built)
      return built.takeError();
    Expected<Value> built = buildArm(ifThenOp.getValue(index), *value);
    if (!built)
      return built.takeError();
    values.push_back(*built);
  }

  // Substrait may leave the `else` out, which makes the result NULL when
  // no condition holds. The dialect always writes the arm, so that a
  // reader need not know the rule to know what the operation produces.
  Type resultType;
  if (otherwise) {
    Expected<Value> built = buildArm(ifThenOp.getOtherwise(), *otherwise);
    if (!built)
      return built.takeError();
    resultType = built->getType();
  } else {
    resultType =
        NullableType::get(builder_.getContext(), meldsql::valueTypeOf(values.front().getType()));
    OpBuilder::InsertionGuard guard(builder_);
    builder_.createBlock(&ifThenOp.getOtherwise());
    builder_.create<YieldOp>(loc_, builder_.create<NullOp>(loc_, resultType).getResult());
  }
  ifThenOp.getResult().setType(resultType);

  // Every arm yields the type of the operation exactly, so where
  // Substrait's arms disagree the conversion that reconciles them is
  // written here rather than left to a backend to guess at.
  for (auto [index, value] : enumerate(values)) {
    if (value.getType() == resultType)
      continue;
    auto yieldOp = cast<YieldOp>(ifThenOp.getValue(index).front().getTerminator());
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPoint(yieldOp);
    yieldOp.setOperand(0,
                       builder_
                           .create<CastOp>(loc_, resultType, value,
                                           CastFailureBehaviorAttr::get(builder_.getContext(),
                                                                        CastFailureBehavior::Error))
                           .getResult());
  }
  return ifThenOp.getResult();
}

Expected<Value> Importer::importExpression(const json::Object &expression, const Scope &scope,
                                           bool stringAllowed) {
  Expected<Value> value = [&]() -> Expected<Value> {
    if (const json::Object *selection = expression.getObject("selection"))
      return importSelection(*selection, scope);
    if (const json::Object *literal = expression.getObject("literal"))
      return importLiteralExpression(*literal);
    if (const json::Object *call = expression.getObject("scalarFunction"))
      return importScalarFunction(*call, scope);
    if (const json::Object *cast = expression.getObject("cast"))
      return importCast(*cast, scope);
    if (const json::Object *ifThen = expression.getObject("ifThen"))
      return importIfThen(*ifThen, scope);

    if (expression.size() == 1)
      return meldsql::fail("Meld has no expression for Substrait's '" +
                           StringRef(expression.begin()->first) + "'");
    return meldsql::fail("an expression that is not one of Substrait's");
  }();

  // A string is only ever compared against a column of codes, which is
  // what says which strings it is one of. Anywhere else it is a value Meld
  // has no type for, and would be one the verifier turned down.
  if (value && !stringAllowed && isa<StringType>(meldsql::valueTypeOf(value->getType())))
    return meldsql::fail("a string outside a comparison with a column of codes, which is the "
                         "only string Meld has");
  return value;
}

//===----------------------------------------------------------------------===//
// Relations
//===----------------------------------------------------------------------===//

Scope Importer::openRegion(Region &region, const Relation &input) {
  ArrayRef<Type> types = input.physicalTypes();
  SmallVector<Location> locations(types.size(), loc_);
  Block *block = builder_.createBlock(&region, region.end(), types, locations);
  return Scope{block, input.emit};
}

Expected<Relation> Importer::applyEmit(Relation relation, const json::Object &rel) {
  const json::Object *common = rel.getObject("common");
  const json::Object *emit = common ? common->getObject("emit") : nullptr;
  if (!emit)
    return relation;

  const json::Array *mapping = emit->getArray("outputMapping");
  SmallVector<unsigned> chosen;
  if (mapping) {
    for (const json::Value &entry : *mapping) {
      std::optional<int64_t> field = meldsql::readInteger(entry);
      if (!field || *field < 0 || static_cast<size_t>(*field) >= relation.size())
        return meldsql::fail("an emit mapping naming a field the relation does not have");
      chosen.push_back(relation.emit[*field]);
    }
  }
  relation.emit = std::move(chosen);
  return relation;
}

Expected<Relation> Importer::importInput(const json::Object &rel, StringRef what) {
  const json::Object *input = rel.getObject("input");
  if (!input)
    return meldsql::fail("a " + what + " with no input");
  return importRel(*input);
}

Expected<Relation> Importer::importRead(const json::Object &read) {
  if (read.get("filter") || read.get("bestEffortFilter"))
    return meldsql::fail("a scan with a filter pushed into it, which the dialect does not "
                         "carry yet");

  const json::Object *namedTable = read.getObject("namedTable");
  if (!namedTable)
    return meldsql::fail("a scan of something other than a named table");

  Expected<SmallVector<std::string>> names = readStrings(*namedTable, "names", "a named table");
  if (!names)
    return names.takeError();
  if (names->empty())
    return meldsql::fail("a named table with no name");

  Expected<const meldsql::Table &> table = catalog_.resolve(*names);
  if (!table)
    return table.takeError();

  const json::Object *baseSchema = read.getObject("baseSchema");
  if (!baseSchema)
    return meldsql::fail("a scan of '" + table->name() + "' that does not say what it reads");

  Expected<SmallVector<std::string>> columnNames =
      readStrings(*baseSchema, "names", "the schema of '" + table->name() + "'");
  if (!columnNames)
    return columnNames.takeError();

  const json::Object *structure = baseSchema->getObject("struct");
  const json::Array *types = structure ? structure->getArray("types") : nullptr;
  if (!types || types->size() != columnNames->size())
    return meldsql::fail("the schema of '" + table->name() + "' names " +
                         Twine(columnNames->size()) + " columns and types " +
                         Twine(types ? types->size() : 0));

  SmallVector<Type> columnTypes;
  for (auto [name, type] : zip_equal(*columnNames, *types)) {
    const json::Object *object = type.getAsObject();
    if (!object)
      return meldsql::fail("the column '" + name + "' of '" + table->name() + "' has no type");
    Expected<Type> imported = meldsql::importType(*object, builder_, table->domainOf(name));
    if (!imported)
      return joinErrors(meldsql::fail("the column '" + name + "' of '" + table->name() + "': "),
                        imported.takeError());
    // Text Meld reads as the codes of a domain and no other way, and the
    // file this one is in records no domain for it.
    if (isa<StringType>(meldsql::valueTypeOf(*imported)))
      return meldsql::fail("the column '" + name + "' of '" + table->name() +
                           "' holds text, which Meld reads only where a store has encoded it "
                           "and recorded the domain");
    columnTypes.push_back(*imported);
  }

  // Substrait's projection on a scan chooses among the base schema's
  // columns, and the dialect's scan names the columns it reads, so the
  // two are the same thing and the projection lands here rather than in
  // an `emit`. A scan with no projection reads everything.
  SmallVector<unsigned> selected;
  const json::Object *projection = read.getObject("projection");
  const json::Object *select = projection ? projection->getObject("select") : nullptr;
  if (projection && !select)
    return meldsql::fail("a scan of '" + table->name() +
                         "' projected by something other "
                         "than a selection of its columns");
  if (select) {
    const json::Array *items = select->getArray("structItems");
    if (items) {
      for (const json::Value &entry : *items) {
        const json::Object *item = entry.getAsObject();
        std::optional<unsigned> field = item ? meldsql::readFieldIndex(*item) : std::nullopt;
        if (!field || *field >= columnTypes.size())
          return meldsql::fail("a scan of '" + table->name() +
                               "' reading a column it did not declare");
        selected.push_back(*field);
      }
    }
  } else {
    selected = to_vector(seq<unsigned>(0, columnTypes.size()));
  }

  SmallVector<Attribute> readNames;
  SmallVector<Type> readTypes;
  for (unsigned column : selected) {
    readNames.push_back(builder_.getStringAttr((*columnNames)[column]));
    readTypes.push_back(columnTypes[column]);
  }

  // The dialect's table name is the one the binding used, and not the one
  // the plan kept: a producer is free to drop the qualification it
  // resolved the name with, and Meld binds a table by the whole name.
  SmallVector<Attribute> tableName =
      map_to_vector(table->nameParts, [&](const std::string &part) -> Attribute {
        return builder_.getStringAttr(part);
      });

  auto scanOp = builder_.create<NamedTableOp>(
      loc_, RelationType::get(builder_.getContext(), readTypes), builder_.getArrayAttr(tableName),
      builder_.getArrayAttr(readNames));
  return Relation{scanOp.getResult(), to_vector(seq<unsigned>(0, readTypes.size()))};
}

Expected<Relation> Importer::importFilter(const json::Object &filter) {
  const json::Object *condition = filter.getObject("condition");
  if (!condition)
    return meldsql::fail("a filter with no condition");

  Expected<Relation> input = importInput(filter, "filter");
  if (!input)
    return input.takeError();

  // A filter drops rows and not fields, so its result is its input.
  auto filterOp = builder_.create<FilterOp>(loc_, input->value.getType(), input->value);
  {
    OpBuilder::InsertionGuard guard(builder_);
    Scope scope = openRegion(filterOp.getCondition(), *input);
    Expected<Value> kept = importExpression(*condition, scope);
    if (!kept)
      return kept.takeError();
    builder_.create<YieldOp>(loc_, *kept);
  }
  return applyEmit(Relation{filterOp.getResult(), input->emit}, filter);
}

Expected<Relation> Importer::importProject(const json::Object &project) {
  Expected<Relation> input = importInput(project, "project");
  if (!input)
    return input.takeError();

  const json::Array *expressions = project.getArray("expressions");
  unsigned computed = expressions ? expressions->size() : 0;

  // Substrait's project appends its expressions to the input's fields and
  // then chooses among them. The dialect's region yields the output row
  // directly, so the choice is made here and there is no `emit` left for
  // the next relation to carry.
  SmallVector<unsigned> chosen;
  const json::Object *common = project.getObject("common");
  const json::Object *emit = common ? common->getObject("emit") : nullptr;
  if (emit) {
    const json::Array *mapping = emit->getArray("outputMapping");
    if (mapping) {
      for (const json::Value &entry : *mapping) {
        std::optional<int64_t> field = meldsql::readInteger(entry);
        if (!field || *field < 0 || static_cast<size_t>(*field) >= input->size() + computed)
          return meldsql::fail("an emit mapping naming a field the project does not produce");
        chosen.push_back(*field);
      }
    }

    // A project's expressions are pure, so one the emit does not choose is
    // one nothing will ever read. A bare field reference costs nothing to
    // drop, since the input already has the field, and producers do write
    // those. Dropping anything else means the numbers in the mapping do
    // not count the fields the plan says the input has — a producer that
    // counted them differently writes exactly this — and then every number
    // is off by the difference and names some other column, which answers
    // a different question rather than failing. A query that reads no
    // column of the table it selects from is the shape that happens for.
    for (unsigned expression = 0; expression != computed; ++expression) {
      if (is_contained(chosen, input->size() + expression))
        continue;
      const json::Object *dropped = (*expressions)[expression].getAsObject();
      if (dropped && dropped->get("selection"))
        continue;
      return meldsql::fail("a project whose emit drops a value it computes, so the field "
                           "numbers in the plan do not count the fields the plan says the "
                           "input has");
    }
  } else {
    chosen = to_vector(seq<unsigned>(0, input->size() + computed));
  }

  // The result type is what the region turns out to yield, which is not
  // known until it has been built, so it is written once it is.
  auto projectOp = builder_.create<ProjectOp>(loc_, input->value.getType(), input->value);
  SmallVector<Type> resultTypes;
  {
    OpBuilder::InsertionGuard guard(builder_);
    Scope scope = openRegion(projectOp.getExpressions(), *input);

    SmallVector<Value> produced;
    for (unsigned field = 0; field != input->size(); ++field)
      produced.push_back(scope.field(field));
    if (expressions) {
      for (const json::Value &entry : *expressions) {
        const json::Object *expression = entry.getAsObject();
        if (!expression)
          return meldsql::fail("a projected expression that is not an object");
        Expected<Value> value = importExpression(*expression, scope);
        if (!value)
          return value.takeError();
        produced.push_back(*value);
      }
    }

    SmallVector<Value> row = map_to_vector(chosen, [&](unsigned field) { return produced[field]; });
    resultTypes = map_to_vector(row, [](Value value) { return value.getType(); });
    builder_.create<YieldOp>(loc_, row);
  }
  projectOp.getResult().setType(RelationType::get(builder_.getContext(), resultTypes));

  return Relation{projectOp.getResult(), to_vector(seq<unsigned>(0, resultTypes.size()))};
}

Expected<Relation> Importer::importAggregate(const json::Object &aggregate) {
  Expected<Relation> input = importInput(aggregate, "aggregate");
  if (!input)
    return input.takeError();

  // Substrait holds the grouping expressions on the relation and the
  // grouping sets refer to them by position; it held them inside the set
  // before that, and a producer may still write them there.
  const json::Array *groupingExpressions = aggregate.getArray("groupingExpressions");
  const json::Array *groupings = aggregate.getArray("groupings");
  if (groupings && groupings->size() > 1)
    return meldsql::fail("an aggregation of " + Twine(groupings->size()) +
                         " grouping sets; one meld.aggregate is one grouping set");

  SmallVector<const json::Object *> keys;
  if (groupings && !groupings->empty()) {
    const json::Object *set = groupings->front().getAsObject();
    if (!set)
      return meldsql::fail("a grouping set that is not an object");

    if (const json::Array *references = set->getArray("expressionReferences")) {
      for (const json::Value &entry : *references) {
        std::optional<int64_t> reference = meldsql::readInteger(entry);
        if (!reference || !groupingExpressions || *reference < 0 ||
            static_cast<size_t>(*reference) >= groupingExpressions->size())
          return meldsql::fail("a grouping set naming an expression the plan does not hold");
        const json::Object *expression = (*groupingExpressions)[*reference].getAsObject();
        if (!expression)
          return meldsql::fail("a grouping expression that is not an object");
        keys.push_back(expression);
      }
    } else if (const json::Array *inlined = set->getArray("groupingExpressions")) {
      for (const json::Value &entry : *inlined) {
        const json::Object *expression = entry.getAsObject();
        if (!expression)
          return meldsql::fail("a grouping expression that is not an object");
        keys.push_back(expression);
      }
    }
  }

  const json::Array *measures = aggregate.getArray("measures");

  auto aggregateOp = builder_.create<AggregateOp>(loc_, input->value.getType(), input->value);
  SmallVector<Type> resultTypes;

  {
    OpBuilder::InsertionGuard guard(builder_);
    Scope scope = openRegion(aggregateOp.getKeys(), *input);
    SmallVector<Value> values;
    for (const json::Object *key : keys) {
      Expected<Value> value = importExpression(*key, scope);
      if (!value)
        return value.takeError();
      values.push_back(*value);
    }
    resultTypes = map_to_vector(values, [](Value value) { return value.getType(); });
    builder_.create<YieldOp>(loc_, values);
  }

  {
    OpBuilder::InsertionGuard guard(builder_);
    Scope scope = openRegion(aggregateOp.getMeasures(), *input);
    SmallVector<Value> values;
    if (measures) {
      for (const json::Value &entry : *measures) {
        const json::Object *wrapper = entry.getAsObject();
        const json::Object *measure = wrapper ? wrapper->getObject("measure") : nullptr;
        if (!measure)
          return meldsql::fail("a measure with no aggregate function");
        if (wrapper->get("filter"))
          return meldsql::fail("a measure with a FILTER, which the dialect does not carry yet");

        int64_t reference = measure->getInteger("functionReference").value_or(0);
        FlatSymbolRefAttr callee = take(reference, functionSymbols_);
        if (!callee)
          return meldsql::fail("a measure of function " + Twine(reference) +
                               ", which the plan does not declare");

        const json::Object *outputType = measure->getObject("outputType");
        if (!outputType)
          return meldsql::fail("a measure of '" + callee.getValue() + "' with no result type");
        Expected<Type> resultType = meldsql::importType(*outputType, builder_);
        if (!resultType)
          return resultType.takeError();

        Expected<SmallVector<Value>> arguments = importArguments(*measure, scope);
        if (!arguments)
          return arguments.takeError();
        Expected<DictionaryAttr> options = importOptions(*measure);
        if (!options)
          return options.takeError();

        // Substrait's default invocation is ALL, and the dialect writes
        // which one it is because whether duplicates are counted changes
        // the answer.
        std::optional<StringRef> invocation = measure->getString("invocation");
        AggregateInvocation counts = invocation && *invocation == "AGGREGATION_INVOCATION_DISTINCT"
                                         ? AggregateInvocation::Distinct
                                         : AggregateInvocation::All;

        values.push_back(
            builder_
                .create<MeasureOp>(loc_, *resultType,
                                   AggregateInvocationAttr::get(builder_.getContext(), counts),
                                   callee, *arguments, *options)
                .getResult());
      }
    }
    for (Value value : values)
      resultTypes.push_back(value.getType());
    builder_.create<YieldOp>(loc_, values);
  }

  // The output is the keys followed by the measures, which is the order
  // Substrait emits them in.
  aggregateOp.getResult().setType(RelationType::get(builder_.getContext(), resultTypes));
  return applyEmit(
      Relation{aggregateOp.getResult(), to_vector(seq<unsigned>(0, resultTypes.size()))},
      aggregate);
}

Expected<Relation> Importer::importSort(const json::Object &sort) {
  Expected<Relation> input = importInput(sort, "sort");
  if (!input)
    return input.takeError();

  const json::Array *sorts = sort.getArray("sorts");
  if (!sorts || sorts->empty())
    return meldsql::fail("a sort with no keys");

  SmallVector<Attribute> directions;
  SmallVector<const json::Object *> keys;
  for (const json::Value &entry : *sorts) {
    const json::Object *field = entry.getAsObject();
    if (!field)
      return meldsql::fail("a sort key that is not an object");
    const json::Object *expression = field->getObject("expr");
    if (!expression)
      return meldsql::fail("a sort key with nothing to order by");

    std::optional<StringRef> direction = field->getString("direction");
    if (!direction)
      return meldsql::fail("a sort key that does not say which order it wants");
    Expected<SortDirection> ordering = readSortDirection(*direction);
    if (!ordering)
      return ordering.takeError();

    keys.push_back(expression);
    directions.push_back(SortDirectionAttr::get(builder_.getContext(), *ordering));
  }

  // A sort rearranges rows and neither drops nor computes one, so its
  // result is its input.
  auto sortOp = builder_.create<SortOp>(loc_, input->value.getType(), input->value,
                                        builder_.getArrayAttr(directions));
  {
    OpBuilder::InsertionGuard guard(builder_);
    Scope scope = openRegion(sortOp.getKeys(), *input);
    SmallVector<Value> values;
    for (const json::Object *key : keys) {
      Expected<Value> value = importExpression(*key, scope);
      if (!value)
        return value.takeError();
      values.push_back(*value);
    }
    builder_.create<YieldOp>(loc_, values);
  }
  return applyEmit(Relation{sortOp.getResult(), input->emit}, sort);
}

Expected<Relation> Importer::importFetch(const json::Object &fetch) {
  Expected<Relation> input = importInput(fetch, "fetch");
  if (!input)
    return input.takeError();

  Expected<int64_t> offset = readRowCount(fetch, "offset", 0);
  if (!offset)
    return offset.takeError();
  Expected<int64_t> count = readRowCount(fetch, "count", FetchOp::allRows);
  if (!count)
    return count.takeError();
  if (*offset < 0)
    return meldsql::fail("a fetch skipping " + Twine(*offset) + " rows");
  if (*count < FetchOp::allRows)
    return meldsql::fail("a fetch keeping " + Twine(*count) + " rows");

  auto fetchOp = builder_.create<FetchOp>(loc_, input->value.getType(), input->value,
                                          builder_.getI64IntegerAttr(*offset),
                                          builder_.getI64IntegerAttr(*count));
  return applyEmit(Relation{fetchOp.getResult(), input->emit}, fetch);
}

Expected<Relation> Importer::importPairing(const json::Object &rel, StringRef what) {
  const json::Object *left = rel.getObject("left");
  const json::Object *right = rel.getObject("right");
  if (!left || !right)
    return meldsql::fail("a " + what + " of fewer than two relations");

  Expected<Relation> leftInput = importRel(*left);
  if (!leftInput)
    return leftInput.takeError();
  Expected<Relation> rightInput = importRel(*right);
  if (!rightInput)
    return rightInput.takeError();

  // The plan counts the pairing's fields as the left's and then the
  // right's, which is also the order the dialect's result holds them in.
  // So the two emits laid end to end are the pairing's, the right's
  // shifted past however many fields the left's value really has —
  // which is not how many the plan counts, an emit being free to drop.
  SmallVector<unsigned> emit = leftInput->emit;
  unsigned leftWidth = leftInput->physicalTypes().size();
  for (unsigned field : rightInput->emit)
    emit.push_back(leftWidth + field);

  auto joinOp = builder_.create<CrossJoinOp>(loc_, leftInput->value, rightInput->value);
  return Relation{joinOp.getResult(), std::move(emit)};
}

Expected<Relation> Importer::importCross(const json::Object &cross) {
  Expected<Relation> paired = importPairing(cross, "cross join");
  if (!paired)
    return paired.takeError();
  return applyEmit(std::move(*paired), cross);
}

Expected<Relation> Importer::importJoin(const json::Object &join) {
  // An inner join is a pairing with a condition, and that is the only
  // join Meld has: an outer one answers with rows no pairing holds, so
  // it needs a relation of its own rather than a filter over this one.
  std::optional<StringRef> type = join.getString("type");
  if (type != "JOIN_TYPE_INNER")
    return meldsql::fail("a join of type '" + Twine(type.value_or("none given")) +
                         "', and Meld has only the inner join");
  if (join.get("postJoinFilter"))
    return meldsql::fail("a join with a filter after it, which DuckDB does not produce for an "
                         "inner join and Meld has not been taught to read");

  const json::Object *condition = join.getObject("expression");
  if (!condition)
    return meldsql::fail("an inner join with no condition");

  Expected<Relation> paired = importPairing(join, "join");
  if (!paired)
    return paired.takeError();

  // The condition reads a paired row, so it is the filter the dialect
  // already has, over the fields of both sides at once. Keeping it out
  // of the join is what lets the one lowering serve both: the loops
  // pair the rows and the filter fuses into them, as it fuses into a
  // scan's.
  auto filterOp = builder_.create<FilterOp>(loc_, paired->value.getType(), paired->value);
  {
    OpBuilder::InsertionGuard guard(builder_);
    Scope scope = openRegion(filterOp.getCondition(), *paired);
    Expected<Value> kept = importExpression(*condition, scope);
    if (!kept)
      return kept.takeError();
    builder_.create<YieldOp>(loc_, *kept);
  }
  return applyEmit(Relation{filterOp.getResult(), paired->emit}, join);
}

Expected<Relation> Importer::importRel(const json::Object &rel) {
  if (const json::Object *read = rel.getObject("read")) {
    Expected<Relation> scan = importRead(*read);
    if (!scan)
      return scan.takeError();
    return applyEmit(std::move(*scan), *read);
  }
  if (const json::Object *filter = rel.getObject("filter"))
    return importFilter(*filter);
  if (const json::Object *project = rel.getObject("project"))
    return importProject(*project);
  if (const json::Object *aggregate = rel.getObject("aggregate"))
    return importAggregate(*aggregate);
  if (const json::Object *sort = rel.getObject("sort"))
    return importSort(*sort);
  if (const json::Object *fetch = rel.getObject("fetch"))
    return importFetch(*fetch);
  if (const json::Object *cross = rel.getObject("cross"))
    return importCross(*cross);
  if (const json::Object *join = rel.getObject("join"))
    return importJoin(*join);

  if (rel.size() == 1)
    return meldsql::fail("Meld has no relation for Substrait's '" + StringRef(rel.begin()->first) +
                         "'");
  return meldsql::fail("a relation that is not one of Substrait's");
}

Expected<Relation> Importer::realize(Relation relation) {
  if (relation.isDirect())
    return relation;

  // The fields are not the relation's own, so a project puts them where
  // the plan counts them: it computes nothing and only decides where a
  // value goes, which is the half of a project that is free.
  auto projectOp = builder_.create<ProjectOp>(loc_, relation.value.getType(), relation.value);
  SmallVector<Type> resultTypes;
  {
    OpBuilder::InsertionGuard guard(builder_);
    Scope scope = openRegion(projectOp.getExpressions(), relation);
    SmallVector<Value> row;
    for (unsigned field = 0; field != relation.size(); ++field)
      row.push_back(scope.field(field));
    resultTypes = map_to_vector(row, [](Value value) { return value.getType(); });
    builder_.create<YieldOp>(loc_, row);
  }
  projectOp.getResult().setType(RelationType::get(builder_.getContext(), resultTypes));
  return Relation{projectOp.getResult(), to_vector(seq<unsigned>(0, resultTypes.size()))};
}

//===----------------------------------------------------------------------===//
// Plans and roots
//===----------------------------------------------------------------------===//

Error Importer::importRoot(const json::Object &root) {
  Expected<SmallVector<std::string>> names = readStrings(root, "names", "a root");
  if (!names)
    return names.takeError();

  const json::Object *input = root.getObject("input");
  if (!input)
    return meldsql::fail("a root with no relation under it");

  auto rootOp = builder_.create<RootOp>(
      loc_, builder_.getStrArrayAttr(
                map_to_vector(*names, [](const std::string &name) { return StringRef(name); })));

  OpBuilder::InsertionGuard guard(builder_);
  builder_.createBlock(&rootOp.getBody());

  Expected<Relation> relation = importRel(*input);
  if (!relation)
    return relation.takeError();

  Expected<Relation> realized = realize(*relation);
  if (!realized)
    return realized.takeError();

  if (realized->size() != names->size())
    return meldsql::fail("a root naming " + Twine(names->size()) + " fields of a relation of " +
                         Twine(realized->size()));

  builder_.create<YieldOp>(loc_, realized->value);
  return Error::success();
}

Expected<OwningOpRef<ModuleOp>> Importer::import(const json::Object &plan) {
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc_);
  builder_.setInsertionPointToEnd(module->getBody());

  const json::Object *version = plan.getObject("version");
  auto versionPart = [&](StringRef part) {
    return builder_.getI32IntegerAttr(
        version ? static_cast<int32_t>(version->getInteger(part).value_or(0)) : 0);
  };
  auto planOp = builder_.create<PlanOp>(loc_, versionPart("majorNumber"),
                                        versionPart("minorNumber"), versionPart("patchNumber"));
  builder_.createBlock(&planOp.getBody());

  if (Error error = declareExtensions(plan))
    return std::move(error);

  const json::Array *relations = plan.getArray("relations");
  if (!relations || relations->empty())
    return meldsql::fail("a plan with no relations in it");

  for (const json::Value &entry : *relations) {
    const json::Object *relation = entry.getAsObject();
    const json::Object *root = relation ? relation->getObject("root") : nullptr;
    if (!root)
      return meldsql::fail("a plan relation that is not a root, so nothing names its fields");
    if (Error error = importRoot(*root))
      return std::move(error);
  }

  // The dialect checks a great deal that this does not: that a region
  // takes one argument per field, that a measure stands where a measure
  // may, that a root names as many fields as it yields. Verifying here is
  // what turns a mistake in the import into a message about the plan
  // rather than a crash further down.
  if (failed(verify(*module))) {
    std::string printed;
    raw_string_ostream out(printed);
    module->print(out);
    return meldsql::fail("the imported plan is not a valid meld plan:\n" + printed);
  }
  return module;
}

} // namespace

Expected<OwningOpRef<ModuleOp>>
meldsql::importSubstrait(StringRef json, const meldsql::Catalog &catalog, MLIRContext &context) {
  Expected<llvm::json::Value> parsed = llvm::json::parse(json);
  if (!parsed)
    return joinErrors(fail("the planner's answer is not JSON: "), parsed.takeError());

  const llvm::json::Object *plan = parsed->getAsObject();
  if (!plan)
    return fail("the planner's answer is not a plan");

  context.loadDialect<MeldDialect>();
  Importer importer(context, catalog);
  return importer.import(*plan);
}
