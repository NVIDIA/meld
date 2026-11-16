//===- MeldOps.cpp - Operations in the meld dialect -------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "meld/Runtime/JoinTable.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <algorithm>
#include <optional>

using namespace mlir;
using namespace mlir::meld;

/// Formats a count with its noun, as "1 field" or "2 fields".
static std::string counted(size_t count, StringRef noun) {
  return (Twine(count) + " " + noun + (count == 1 ? "" : "s")).str();
}

//===----------------------------------------------------------------------===//
// The version directive
//===----------------------------------------------------------------------===//
//
// Substrait states a plan's version as three numbers. They are held as three
// attributes so that no unparsable version can be built, and printed as the
// one string a reader expects.

static ParseResult parseVersion(OpAsmParser &parser, IntegerAttr &majorVersion,
                                IntegerAttr &minorVersion, IntegerAttr &patchVersion) {
  SMLoc loc = parser.getCurrentLocation();
  std::string version;
  if (parser.parseString(&version))
    return failure();

  SmallVector<StringRef> components;
  StringRef(version).split(components, '.');
  if (components.size() < 2 || components.size() > 3)
    return parser.emitError(loc) << "expected a version of the form \"major.minor\" or "
                                    "\"major.minor.patch\", got \""
                                 << version << "\"";

  SmallVector<uint32_t, 3> numbers;
  for (StringRef component : components) {
    uint32_t number = 0;
    if (component.empty() || component.getAsInteger(10, number))
      return parser.emitError(loc)
             << "expected each version component to be a number, got \"" << version << "\"";
    numbers.push_back(number);
  }
  // A version with no patch component means patch 0, which is what Substrait
  // reads an absent patch number as.
  if (numbers.size() == 2)
    numbers.push_back(0);

  Builder builder(parser.getContext());
  majorVersion = builder.getI32IntegerAttr(numbers[0]);
  minorVersion = builder.getI32IntegerAttr(numbers[1]);
  patchVersion = builder.getI32IntegerAttr(numbers[2]);
  return success();
}

static void printVersion(OpAsmPrinter &printer, Operation *, IntegerAttr major, IntegerAttr minor,
                         IntegerAttr patch) {
  printer << '"' << major.getInt() << '.' << minor.getInt() << '.' << patch.getInt() << '"';
}

//===----------------------------------------------------------------------===//
// PlanOp
//===----------------------------------------------------------------------===//

LogicalResult PlanOp::verify() {
  for (Operation &op : getBodyBlock())
    if (!isa<ExtensionUrnOp, FunctionOp, RootOp>(op))
      return op.emitOpError() << "is not a declaration or a root, so it cannot appear directly "
                                 "in a meld.plan";
  return success();
}

//===----------------------------------------------------------------------===//
// ExtensionUrnOp
//===----------------------------------------------------------------------===//

LogicalResult ExtensionUrnOp::verify() {
  if (getUrn().empty())
    return emitOpError() << "expected a non-empty URN";
  return success();
}

//===----------------------------------------------------------------------===//
// FunctionOp
//===----------------------------------------------------------------------===//

LogicalResult FunctionOp::verify() {
  if (getName().empty())
    return emitOpError() << "expected a non-empty function name";
  return success();
}

LogicalResult FunctionOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (!symbolTable.lookupNearestSymbolFrom<ExtensionUrnOp>(*this, getUrnAttr()))
    return emitOpError() << "'" << getUrn() << "' does not name a meld.extension_urn";
  return success();
}

//===----------------------------------------------------------------------===//
// RootOp
//===----------------------------------------------------------------------===//

RelationType RootOp::getRelationType() {
  auto yieldOp = cast<YieldOp>(getBody().front().getTerminator());
  if (yieldOp.getValues().size() != 1)
    return {};
  return dyn_cast<RelationType>(yieldOp.getValues().front().getType());
}

LogicalResult RootOp::verify() {
  auto yieldOp = cast<YieldOp>(getBody().front().getTerminator());
  if (yieldOp.getValues().size() != 1)
    return yieldOp.emitOpError() << "expected a root to yield exactly one relation, got "
                                 << counted(yieldOp.getValues().size(), "value");

  Type yieldedType = yieldOp.getValues().front().getType();
  auto relationType = dyn_cast<RelationType>(yieldedType);
  if (!relationType)
    return yieldOp.emitOpError() << "expected a root to yield a relation, got " << yieldedType;

  // Substrait's root names the fields of the relation it wraps, one name per
  // field. Nested types, whose names Substrait flattens into this same list,
  // are not in the dialect yet, so the two counts are simply equal.
  size_t fieldCount = relationType.getFieldTypes().size();
  if (getNames().size() != fieldCount)
    return emitOpError() << "expected one name per field of the yielded "
                            "relation, got "
                         << counted(getNames().size(), "name") << " for "
                         << counted(fieldCount, "field");
  DenseSet<Operation *> seen;
  for (NamedTableOp scanOp : scansOf(*this))
    if (!seen.insert(scanOp).second)
      return scanOp.emitOpError() << "is read twice by one root, so inputs would be ambiguous";
  return success();
}

RootOrdering mlir::meld::rootOrderingOf(RootOp rootOp) {
  auto yieldOp = cast<YieldOp>(rootOp.getBody().front().getTerminator());

  RootOrdering ordering{{}, yieldOp.getValues().front()};
  while (Operation *definingOp = ordering.rows.getDefiningOp()) {
    if (!isa<SortOp, FetchOp>(definingOp))
      break;
    ordering.stages.push_back(definingOp);
    ordering.rows = definingOp->getOperand(0);
  }

  // Collected from the yield downwards, and applied the other way.
  std::reverse(ordering.stages.begin(), ordering.stages.end());
  return ordering;
}

/// Adds the scans `relation` is computed from to `scans`, left to right.
static void collectScans(Value relation, SmallVectorImpl<NamedTableOp> &scans) {
  Operation *definingOp = relation.getDefiningOp();
  if (!definingOp)
    return;
  if (auto scanOp = dyn_cast<NamedTableOp>(definingOp)) {
    scans.push_back(scanOp);
    return;
  }
  // The relations an operation reads, in the order it takes them, which
  // for a join is the left before the right. Every other operand is a
  // value of the enclosing region and reads no table.
  for (Value operand : definingOp->getOperands())
    if (isa<RelationType>(operand.getType()))
      collectScans(operand, scans);
}

SmallVector<NamedTableOp> mlir::meld::scansOf(RootOp rootOp) {
  auto yieldOp = cast<YieldOp>(rootOp.getBody().front().getTerminator());
  if (yieldOp.getValues().empty())
    return {};
  return scansOf(yieldOp.getValues().front());
}

SmallVector<NamedTableOp> mlir::meld::scansOf(Value relation) {
  SmallVector<NamedTableOp> scans;
  collectScans(relation, scans);
  return scans;
}

static StringRef calleeNameOf(CallOp callOp) {
  auto functionOp =
      SymbolTable::lookupNearestSymbolFrom<FunctionOp>(callOp, callOp.getCalleeAttr());
  if (!functionOp)
    return StringRef();
  StringRef key = functionOp.getName();
  return key.take_front(key.find(':'));
}

/// Extract equalities implied by `condition`, null-safe ones among them.
static void collectRequiredEqualities(Value condition, SmallVectorImpl<CallOp> &equalities) {
  auto callOp = condition.getDefiningOp<CallOp>();
  if (!callOp)
    return;

  StringRef name = calleeNameOf(callOp);
  if (name == "equal" || name == "is_not_distinct_from") {
    if (callOp.getArguments().size() == 2)
      equalities.push_back(callOp);
    return;
  }
  if (name != "and")
    return;
  for (Value argument : callOp.getArguments())
    collectRequiredEqualities(argument, equalities);
}

/// Whether a key of this type is spelled one way in the bytes a column
/// holds, which is what pairing on it takes. A float is not, and a string
/// has no fixed width to hash.
static bool isPairableKeyType(Type fieldType) {
  return isa<IntegerType, DateType, TimestampType, DictStringType, DecimalType>(
      valueTypeOf(fieldType));
}

/// Reads a join of `left` and `right` under `conditionRegion` as one
/// narrowed by key, or nothing where it is not one.
static std::optional<EquiJoin> equiJoinOf(Operation *joinOp, Value left, Value right,
                                          Region &conditionRegion) {
  auto buildScan = right.getDefiningOp<NamedTableOp>();
  if (!buildScan)
    return std::nullopt;

  auto leftWidth = static_cast<unsigned>(cast<RelationType>(left.getType()).getFieldTypes().size());
  Block &condition = conditionRegion.front();

  SmallVector<CallOp> equalities;
  collectRequiredEqualities(cast<YieldOp>(condition.getTerminator()).getValues().front(),
                            equalities);

  EquiJoin join{joinOp, left, &conditionRegion, buildScan, {}, {}};
  for (CallOp callOp : equalities) {
    auto probe = dyn_cast<BlockArgument>(callOp.getArguments()[0]);
    auto build = dyn_cast<BlockArgument>(callOp.getArguments()[1]);
    if (!probe || !build || probe.getOwner() != &condition || build.getOwner() != &condition)
      continue;

    // Canonicalize the sides so that the left is the one a table is built over.
    if (probe.getArgNumber() >= leftWidth)
      std::swap(probe, build);
    if (probe.getArgNumber() >= leftWidth || build.getArgNumber() < leftWidth)
      continue;

    if (valueTypeOf(probe.getType()) != valueTypeOf(build.getType()) ||
        !isPairableKeyType(probe.getType()))
      continue;

    if (calleeNameOf(callOp) == "is_not_distinct_from" && join.probeFields.size() < meldMaxJoinKeys)
      join.nullSafeKeys |= uint64_t{1} << join.probeFields.size();
    join.probeFields.push_back(probe.getArgNumber());
    join.buildColumns.push_back(build.getArgNumber() - leftWidth);
  }

  if (join.probeFields.empty() || join.probeFields.size() > meldMaxJoinKeys)
    return std::nullopt;
  return join;
}

/// Adds the joins `relation` is computed from to `joins`.
static void collectEquiJoins(Value relation, SmallVectorImpl<EquiJoin> &joins) {
  Operation *definingOp = relation.getDefiningOp();
  if (!definingOp)
    return;

  std::optional<EquiJoin> join;
  if (auto filterOp = dyn_cast<FilterOp>(definingOp))
    if (auto pairOp = filterOp.getInput().getDefiningOp<CrossJoinOp>())
      join = equiJoinOf(filterOp, pairOp.getLeft(), pairOp.getRight(), filterOp.getCondition());
  if (auto joinOp = dyn_cast<JoinOp>(definingOp))
    join = equiJoinOf(joinOp, joinOp.getLeft(), joinOp.getRight(), joinOp.getCondition());
  if (join)
    joins.push_back(std::move(*join));

  for (Value operand : definingOp->getOperands())
    if (isa<RelationType>(operand.getType()))
      collectEquiJoins(operand, joins);
}

SmallVector<EquiJoin> mlir::meld::equiJoinsOf(RootOp rootOp) {
  SmallVector<EquiJoin> joins;
  auto yieldOp = cast<YieldOp>(rootOp.getBody().front().getTerminator());
  if (!yieldOp.getValues().empty())
    collectEquiJoins(yieldOp.getValues().front(), joins);
  return joins;
}

/// The column field `field` of `relation` reads, walking down the stages
/// it was computed by until one of them says.
static GroupKeyColumn columnOfField(Value relation, unsigned field) {
  Operation *definingOp = relation.getDefiningOp();
  if (!definingOp)
    return {};

  // A scan is where a field stops being a position and becomes a name.
  if (auto scanOp = dyn_cast<NamedTableOp>(definingOp))
    return {scanOp.getTableAttr(), cast<StringAttr>(scanOp.getColumns()[field])};

  // Stages that keep the fields they were handed: one drops rows, one
  // puts them in order and one takes a window of them, and a field is in
  // the same place above all three as below.
  if (isa<FilterOp, SortOp, FetchOp>(definingOp))
    return columnOfField(definingOp->getOperand(0), field);

  // A projection is the one stage that moves a field, and only where it
  // computes nothing is there a field below to point at.
  if (auto projectOp = dyn_cast<ProjectOp>(definingOp)) {
    auto chosen = projectOp.getChosenFields();
    if (!chosen)
      return {};
    return columnOfField(projectOp.getInput(), (*chosen)[field]);
  }

  // A pairing's fields are the left's followed by the right's.
  if (auto joinOp = dyn_cast<CrossJoinOp>(definingOp)) {
    auto left = cast<RelationType>(joinOp.getLeft().getType());
    unsigned fields = left.getFieldTypes().size();
    return field < fields ? columnOfField(joinOp.getLeft(), field)
                          : columnOfField(joinOp.getRight(), field - fields);
  }

  // A join's left fields are the left's rows as they were. What follows them
  // is NULL where a row had no match, or the mark, neither of them a column.
  if (auto joinOp = dyn_cast<JoinOp>(definingOp)) {
    if (field < joinOp.getLeft().getType().getFieldTypes().size())
      return columnOfField(joinOp.getLeft(), field);
    return {};
  }

  return {};
}

SmallVector<GroupKeyColumn> mlir::meld::groupKeyColumnsOf(AggregateOp aggregateOp) {
  Block &keys = aggregateOp.getKeys().front();
  auto keysYield = cast<YieldOp>(keys.getTerminator());

  return llvm::map_to_vector(keysYield.getValues(), [&](Value key) -> GroupKeyColumn {
    // The block arguments are the input's fields, so a key that is one is
    // a field read and a key that is anything else is worked out from
    // them.
    auto field = dyn_cast<BlockArgument>(key);
    if (!field || field.getOwner() != &keys)
      return {};
    return columnOfField(aggregateOp.getInput(), field.getArgNumber());
  });
}

StringRef mlir::meld::domainOfStringConstant(Value value) {
  for (Operation *user : value.getUsers()) {
    auto callOp = dyn_cast<CallOp>(user);
    if (!callOp)
      continue;
    for (Value argument : callOp.getArguments())
      if (auto dictType = dyn_cast<DictStringType>(valueTypeOf(argument.getType())))
        return dictType.getDomain();
  }
  return StringRef();
}

AggregateAnswer mlir::meld::aggregateAnswerOf(RootOp rootOp) {
  // What stands between the aggregation and the yield, nearest the yield
  // first. Only projections can: anything else is a stage the rows go
  // through, and there are no rows left above an aggregation. An ordering
  // is neither — it is a pass over the rows the aggregation answered
  // with — so the answer is read from under it.
  SmallVector<ProjectOp> projections;
  Value relation = rootOrderingOf(rootOp).rows;
  while (auto projectOp = relation.getDefiningOp<ProjectOp>()) {
    projections.push_back(projectOp);
    relation = projectOp.getInput();
  }

  AggregateAnswer answer;
  auto aggregateOp = relation.getDefiningOp<AggregateOp>();
  if (!aggregateOp)
    return answer;

  // Composed from the aggregation upwards: each projection chooses among
  // the columns the one below it chose, so folding them in that order
  // leaves one choice made directly on the aggregation.
  auto columns = llvm::to_vector(
      llvm::seq<unsigned>(0, aggregateOp.getResult().getType().getFieldTypes().size()));
  for (ProjectOp projectOp : llvm::reverse(projections)) {
    auto chosen = projectOp.getChosenFields();
    if (!chosen)
      return answer;
    columns = llvm::map_to_vector(*chosen, [&](unsigned field) { return columns[field]; });
  }

  answer.aggregateOp = aggregateOp;
  if (!projections.empty())
    answer.columns = std::move(columns);
  return answer;
}

//===----------------------------------------------------------------------===//
// NamedTableOp
//===----------------------------------------------------------------------===//

LogicalResult NamedTableOp::verify() {
  if (getTable().empty())
    return emitOpError() << "expected a table name of at least one part";
  for (auto [position, part] : llvm::enumerate(getTable().getAsRange<StringAttr>()))
    if (part.empty())
      return emitOpError() << "expected part " << position << " of the table name to be non-empty";

  DenseSet<StringRef> seen;
  for (auto [position, column] : llvm::enumerate(getColumns().getAsRange<StringAttr>())) {
    if (column.empty())
      return emitOpError() << "expected column " << position << " to have a non-empty name";
    if (!seen.insert(column.getValue()).second)
      return emitOpError() << "column '" << column.getValue()
                           << "' is named twice, so a reference to it by name "
                              "would be ambiguous";
  }

  size_t fieldCount = getResult().getType().getFieldTypes().size();
  if (getColumns().size() != fieldCount)
    return emitOpError() << "expected one column name per field of the result, "
                            "got "
                         << counted(getColumns().size(), "name") << " for "
                         << counted(fieldCount, "field");
  return success();
}

//===----------------------------------------------------------------------===//
// Relational operations with an expression region
//===----------------------------------------------------------------------===//
//
// An expression region's block takes one argument per field of its input, so
// the input's relation type is exactly the relation of those argument types.
// Parsing derives the operand's type from them rather than having the schema
// appear a second time, which on a table as wide as lineitem is the
// difference between a readable operation and an unreadable one. Each
// operation's verifier keeps the two in step for IR built programmatically,
// so printing a verified operation always parses back to the same thing.

/// Parses `%input attributes {...} { ^bb0(%f0: T0, ...): ... }`, resolving
/// `%input` against the relation of the region's block argument types.
static ParseResult parseInputAndRegion(OpAsmParser &parser, OperationState &state,
                                       RelationType &inputType) {
  OpAsmParser::UnresolvedOperand input;
  if (parser.parseOperand(input) || parser.parseOptionalAttrDictWithKeyword(state.attributes))
    return failure();

  Region *region = state.addRegion();
  SMLoc regionLoc = parser.getCurrentLocation();
  if (parser.parseRegion(*region))
    return failure();
  if (region->empty())
    return parser.emitError(regionLoc)
           << "expected a region with one block, taking one argument per "
              "field of the input";

  SmallVector<Type> fieldTypes(region->front().getArgumentTypes());
  inputType =
      parser.getChecked<RelationType>(regionLoc, parser.getContext(), ArrayRef<Type>(fieldTypes));
  if (!inputType)
    return failure();
  return parser.resolveOperand(input, inputType, state.operands);
}

static void printInputAndRegion(OpAsmPrinter &printer, Operation *op, Value input, Region &region,
                                ArrayRef<StringRef> elidedAttrs = {}) {
  printer << ' ' << input;
  printer.printOptionalAttrDictWithKeyword(op->getAttrs(), elidedAttrs);
  printer << ' ';
  printer.printRegion(region);
}

/// Which field of its input each value `block` yields is, when every one
/// of them is a field rather than a value worked out from the fields.
/// Nothing when any of them is computed.
static std::optional<SmallVector<unsigned>> yieldedFieldsOf(Block &block) {
  auto yieldOp = cast<YieldOp>(block.getTerminator());

  SmallVector<unsigned> fields;
  fields.reserve(yieldOp.getValues().size());
  for (Value yielded : yieldOp.getValues()) {
    // A yielded block argument is the input field of that position and
    // nothing else. Anything else was worked out from the fields, even
    // where it was worked out: a value from an enclosing region is a
    // field of no row of this one.
    auto argument = dyn_cast<BlockArgument>(yielded);
    if (!argument || argument.getOwner() != &block)
      return std::nullopt;
    fields.push_back(argument.getArgNumber());
  }
  return fields;
}

/// Checks that `block` takes one argument per field of `relationType`, which
/// is what makes a field reference a use of argument `i`.
static LogicalResult verifyFieldArguments(Operation *op, Block &block, RelationType relationType) {
  auto fieldTypes = relationType.getFieldTypes();
  if (block.getNumArguments() != fieldTypes.size())
    return op->emitOpError() << "expected the region to take one argument per field of the "
                                "input, got "
                             << counted(block.getNumArguments(), "argument") << " for "
                             << counted(fieldTypes.size(), "field");

  for (auto [position, fieldType] : llvm::enumerate(fieldTypes)) {
    Type argumentType = block.getArgument(position).getType();
    if (argumentType != fieldType)
      return op->emitOpError() << "expected region argument " << position << " to have the type "
                               << "of the input's field " << position << ", " << fieldType
                               << ", got " << argumentType;
  }
  return success();
}

/// Whether `type` is what a condition may be: `i1`, optionally nullable.
static bool isConditionType(Type type) {
  if (auto nullableType = dyn_cast<NullableType>(type))
    type = nullableType.getValueType();
  auto intType = dyn_cast<IntegerType>(type);
  return intType && intType.getWidth() == 1;
}

//===----------------------------------------------------------------------===//
// FilterOp
//===----------------------------------------------------------------------===//

ParseResult FilterOp::parse(OpAsmParser &parser, OperationState &state) {
  RelationType inputType;
  if (parseInputAndRegion(parser, state, inputType))
    return failure();
  // A filter drops rows, not fields, so its result is its input.
  state.addTypes(inputType);
  return success();
}

void FilterOp::print(OpAsmPrinter &printer) {
  printInputAndRegion(printer, *this, getInput(), getCondition());
}

LogicalResult FilterOp::verify() {
  Block &block = getCondition().front();
  if (failed(verifyFieldArguments(*this, block, getInput().getType())))
    return failure();

  auto yieldOp = cast<YieldOp>(block.getTerminator());
  if (yieldOp.getValues().size() != 1)
    return yieldOp.emitOpError() << "expected a filter to yield exactly one condition, got "
                                 << counted(yieldOp.getValues().size(), "value");

  Type conditionType = yieldOp.getValues().front().getType();
  if (!isConditionType(conditionType))
    return yieldOp.emitOpError() << "expected a condition of type i1 or !meld.nullable<i1>, got "
                                 << conditionType;
  return success();
}

//===----------------------------------------------------------------------===//
// ProjectOp
//===----------------------------------------------------------------------===//

ParseResult ProjectOp::parse(OpAsmParser &parser, OperationState &state) {
  RelationType inputType;
  if (parseInputAndRegion(parser, state, inputType))
    return failure();

  // Unlike a filter's, a project's result type is not implied by its input.
  Type resultType;
  if (parser.parseColon() || parser.parseType(resultType))
    return failure();
  state.addTypes(resultType);
  return success();
}

void ProjectOp::print(OpAsmPrinter &printer) {
  printInputAndRegion(printer, *this, getInput(), getExpressions());
  printer << " : " << getResult().getType();
}

std::optional<SmallVector<unsigned>> ProjectOp::getChosenFields() {
  return yieldedFieldsOf(getExpressions().front());
}

LogicalResult ProjectOp::verify() {
  Block &block = getExpressions().front();
  if (failed(verifyFieldArguments(*this, block, getInput().getType())))
    return failure();

  auto yieldOp = cast<YieldOp>(block.getTerminator());
  auto resultFieldTypes = getResult().getType().getFieldTypes();
  if (yieldOp.getValues().size() != resultFieldTypes.size())
    return yieldOp.emitOpError() << "expected one value per field of the result, got "
                                 << counted(yieldOp.getValues().size(), "value") << " for "
                                 << counted(resultFieldTypes.size(), "field");

  for (auto [position, fieldType] : llvm::enumerate(resultFieldTypes)) {
    Type yieldedType = yieldOp.getValues()[position].getType();
    if (yieldedType != fieldType)
      return yieldOp.emitOpError()
             << "expected value " << position << " to have the type of the "
             << "result's field " << position << ", " << fieldType << ", got " << yieldedType;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// CrossJoinOp
//===----------------------------------------------------------------------===//

LogicalResult CrossJoinOp::inferReturnTypes(MLIRContext *context, std::optional<Location>,
                                            ValueRange operands, DictionaryAttr, OpaqueProperties,
                                            RegionRange,
                                            SmallVectorImpl<Type> &inferredReturnTypes) {
  // A pair is one row's fields and then the other's, which is the order
  // Substrait's `CrossRel` puts them in too.
  Adaptor adaptor(operands);
  auto fieldTypes =
      llvm::to_vector(cast<RelationType>(adaptor.getLeft().getType()).getFieldTypes());
  llvm::append_range(fieldTypes, cast<RelationType>(adaptor.getRight().getType()).getFieldTypes());
  inferredReturnTypes.push_back(RelationType::get(context, fieldTypes));
  return success();
}

//===----------------------------------------------------------------------===//
// CallOp
//===----------------------------------------------------------------------===//

/// Checks the function options of a call or a measure. Substrait's
/// `FunctionOption` is a name and the preferences for it, in the order they
/// should be tried, so an option with no preference says nothing.
static LogicalResult verifyOptions(Operation *op, DictionaryAttr options) {
  if (!options)
    return success();

  for (NamedAttribute option : options) {
    auto preferences = dyn_cast<ArrayAttr>(option.getValue());
    if (!preferences)
      return op->emitOpError() << "expected option '" << option.getName().getValue()
                               << "' to be an array of preferences, got " << option.getValue();
    if (preferences.empty())
      return op->emitOpError() << "expected option '" << option.getName().getValue()
                               << "' to state at least one preference";
    for (auto [position, preference] : llvm::enumerate(preferences)) {
      auto preferenceAttr = dyn_cast<StringAttr>(preference);
      if (!preferenceAttr || preferenceAttr.empty())
        return op->emitOpError() << "expected preference " << position << " of option '"
                                 << option.getName().getValue()
                                 << "' to be a non-empty string, got " << preference;
    }
  }
  return success();
}

/// Parses a call's arguments, values and enums in the order they stand, and
/// keeps where each enum stood among them.
static ParseResult parseCallArguments(OpAsmParser &parser,
                                      SmallVectorImpl<OpAsmParser::UnresolvedOperand> &values,
                                      DenseI32ArrayAttr &enumPositions, ArrayAttr &enumValues) {
  SmallVector<int32_t> positions;
  SmallVector<Attribute> enums;
  auto parseArgument = [&]() -> ParseResult {
    OpAsmParser::UnresolvedOperand value;
    OptionalParseResult parsedValue = parser.parseOptionalOperand(value);
    if (parsedValue.has_value()) {
      values.push_back(value);
      return *parsedValue;
    }
    StringRef keyword;
    if (parser.parseOptionalKeyword(&keyword))
      return parser.emitError(parser.getCurrentLocation(),
                              "expected a value, or a keyword as an enum argument");
    positions.push_back(values.size() + enums.size());
    enums.push_back(parser.getBuilder().getStringAttr(keyword));
    return success();
  };
  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Paren, parseArgument))
    return failure();
  if (!enums.empty()) {
    enumPositions = parser.getBuilder().getDenseI32ArrayAttr(positions);
    enumValues = parser.getBuilder().getArrayAttr(enums);
  }
  return success();
}

static void printCallArguments(OpAsmPrinter &printer, Operation *, OperandRange values,
                               DenseI32ArrayAttr enumPositions, ArrayAttr enumValues) {
  ArrayRef<int32_t> positions = enumPositions ? enumPositions.asArrayRef() : ArrayRef<int32_t>();
  printer << '(';
  unsigned value = 0, enumAt = 0;
  for (unsigned position = 0; position < values.size() + positions.size(); ++position) {
    if (position)
      printer << ", ";
    if (enumAt < positions.size() && positions[enumAt] == static_cast<int32_t>(position))
      printer << cast<StringAttr>(enumValues[enumAt++]).getValue();
    else
      printer << values[value++];
  }
  printer << ')';
}

std::optional<StringRef> CallOp::getEnumArgument(unsigned position) {
  if (!getEnumPositionsAttr())
    return std::nullopt;
  for (auto [at, value] : llvm::zip_equal(*getEnumPositions(), getEnumValuesAttr()))
    if (at == static_cast<int32_t>(position))
      return cast<StringAttr>(value).getValue();
  return std::nullopt;
}

LogicalResult CallOp::verify() {
  DenseI32ArrayAttr positions = getEnumPositionsAttr();
  ArrayAttr values = getEnumValuesAttr();
  if (bool(positions) != bool(values) ||
      (positions && positions.size() != static_cast<int64_t>(values.size())))
    return emitOpError() << "expected a value for each enum argument's position";
  if (positions) {
    int64_t arguments = getArguments().size() + positions.size();
    int32_t previous = -1;
    for (int32_t position : positions.asArrayRef()) {
      if (position <= previous || position >= arguments)
        return emitOpError() << "expected enum argument positions in order and among the "
                             << arguments << " arguments, got " << positions;
      previous = position;
    }
  }
  return verifyOptions(*this, getOptionsAttr());
}

LogicalResult CallOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (!symbolTable.lookupNearestSymbolFrom<FunctionOp>(*this, getCalleeAttr()))
    return emitOpError() << "'" << getCallee() << "' does not name a meld.function";
  return success();
}

//===----------------------------------------------------------------------===//
// CastOp
//===----------------------------------------------------------------------===//

/// Parses an enumeration written as the bare keyword it was declared with,
/// rather than as the attribute's standalone spelling, which would repeat
/// the name of the operation it belongs to. `expected` lists the keywords
/// for the error, as "'error' or 'return_null'".
template <typename AttrT, typename SymbolizeFn>
static ParseResult parseEnumKeyword(OpAsmParser &parser, AttrT &attr, SymbolizeFn symbolize,
                                    const Twine &expected) {
  SMLoc loc = parser.getCurrentLocation();
  StringRef keyword;
  if (parser.parseKeyword(&keyword))
    return failure();

  auto value = symbolize(keyword);
  if (!value)
    return parser.emitError(loc) << "expected " << expected << ", got '" << keyword << "'";

  attr = AttrT::get(parser.getContext(), *value);
  return success();
}

static ParseResult parseCastFailureBehavior(OpAsmParser &parser,
                                            CastFailureBehaviorAttr &behavior) {
  return parseEnumKeyword(
      parser, behavior, [](StringRef keyword) { return symbolizeCastFailureBehavior(keyword); },
      "'error' or 'return_null'");
}

static void printCastFailureBehavior(OpAsmPrinter &printer, Operation *,
                                     CastFailureBehaviorAttr behavior) {
  printer << stringifyCastFailureBehavior(behavior.getValue());
}

LogicalResult CastOp::verify() {
  Type input = getInput().getType();
  Type result = getResult().getType();

  if (input == result)
    return emitOpError() << "casts " << input << " to itself";

  if (isa<DictStringType>(valueTypeOf(input)) || isa<DictStringType>(valueTypeOf(result)))
    return emitOpError() << "casts " << input << " to " << result << " is invalid";

  bool resultIsNullable = isa<NullableType>(result);
  if (isa<NullableType>(input) && !resultIsNullable)
    return emitOpError() << "casts from " << input << ", which may be NULL, to " << result
                         << ", which may not";

  if (getFailure() == CastFailureBehavior::ReturnNull && !resultIsNullable)
    return emitOpError() << "returns NULL on failure, but " << result << " has no NULL to return";

  return success();
}

//===----------------------------------------------------------------------===//
// JoinOp
//===----------------------------------------------------------------------===//

static ParseResult parseJoinKind(OpAsmParser &parser, JoinKindAttr &kind) {
  return parseEnumKeyword(
      parser, kind, [](StringRef keyword) { return symbolizeJoinKind(keyword); },
      "'left', 'left_semi', 'left_anti' or 'left_mark'");
}

static void printJoinKind(OpAsmPrinter &printer, Operation *, JoinKindAttr kind) {
  printer << stringifyJoinKind(kind.getValue());
}

LogicalResult JoinOp::inferReturnTypes(MLIRContext *context, std::optional<Location>,
                                       ValueRange operands, DictionaryAttr attributes,
                                       OpaqueProperties properties, RegionRange regions,
                                       SmallVectorImpl<Type> &inferredReturnTypes) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto fieldTypes =
      llvm::to_vector(cast<RelationType>(adaptor.getLeft().getType()).getFieldTypes());
  switch (adaptor.getKind()) {
  case JoinKind::Left: {
    // A row with no match has NULLs where its partner's fields would be.
    auto rightType = cast<RelationType>(adaptor.getRight().getType());
    for (Type fieldType : rightType.getFieldTypes())
      fieldTypes.push_back(isa<NullableType>(fieldType) ? fieldType
                                                        : NullableType::get(context, fieldType));
    break;
  }
  case JoinKind::LeftSemi:
  case JoinKind::LeftAnti:
    break;
  case JoinKind::LeftMark:
    fieldTypes.push_back(NullableType::get(context, IntegerType::get(context, 1)));
    break;
  }
  inferredReturnTypes.push_back(RelationType::get(context, fieldTypes));
  return success();
}

LogicalResult JoinOp::verify() {
  // The pair's fields, as a filter above a cross join is handed them.
  auto pairTypes = llvm::to_vector(getLeft().getType().getFieldTypes());
  llvm::append_range(pairTypes, getRight().getType().getFieldTypes());
  Block &block = getCondition().front();
  if (failed(verifyFieldArguments(*this, block, RelationType::get(getContext(), pairTypes))))
    return failure();

  auto yieldOp = cast<YieldOp>(block.getTerminator());
  if (yieldOp.getValues().size() != 1)
    return yieldOp.emitOpError() << "expected a join to yield exactly one condition, got "
                                 << counted(yieldOp.getValues().size(), "value");

  Type conditionType = yieldOp.getValues().front().getType();
  if (!isConditionType(conditionType))
    return yieldOp.emitOpError() << "expected a condition of type i1 or !meld.nullable<i1>, got "
                                 << conditionType;
  return success();
}

//===----------------------------------------------------------------------===//
// MeasureOp
//===----------------------------------------------------------------------===//

static ParseResult parseAggregateInvocation(OpAsmParser &parser,
                                            AggregateInvocationAttr &invocation) {
  return parseEnumKeyword(
      parser, invocation, [](StringRef keyword) { return symbolizeAggregateInvocation(keyword); },
      "'all' or 'distinct'");
}

static void printAggregateInvocation(OpAsmPrinter &printer, Operation *,
                                     AggregateInvocationAttr invocation) {
  printer << stringifyAggregateInvocation(invocation.getValue());
}

LogicalResult MeasureOp::verify() {
  // A measure is one of an aggregate's measures, and the only place an
  // aggregate function may stand. Anywhere else, including nested inside
  // another measure's arguments, it would be an aggregation the operation it
  // sits in does not describe.
  auto aggregateOp = dyn_cast<AggregateOp>((*this)->getParentOp());
  if (!aggregateOp || (*this)->getParentRegion() != &aggregateOp.getMeasures())
    return emitOpError() << "expected to stand directly in the measures region of a "
                            "meld.aggregate";

  for (auto [position, argument] : llvm::enumerate(getArguments())) {
    if (argument.getDefiningOp<MeasureOp>())
      return emitOpError() << "expected argument " << position
                           << " not to be another measure; an aggregate of an "
                              "aggregate is a second meld.aggregate";
  }

  return verifyOptions(*this, getOptionsAttr());
}

LogicalResult MeasureOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (!symbolTable.lookupNearestSymbolFrom<FunctionOp>(*this, getCalleeAttr()))
    return emitOpError() << "'" << getCallee() << "' does not name a meld.function";
  return success();
}

//===----------------------------------------------------------------------===//
// AggregateOp
//===----------------------------------------------------------------------===//

ParseResult AggregateOp::parse(OpAsmParser &parser, OperationState &state) {
  OpAsmParser::UnresolvedOperand input;
  if (parser.parseOperand(input) || parser.parseOptionalAttrDictWithKeyword(state.attributes) ||
      parser.parseKeyword("keys"))
    return failure();

  SMLoc keysLoc = parser.getCurrentLocation();
  Region *keys = state.addRegion();
  if (parser.parseRegion(*keys) || parser.parseKeyword("measures") ||
      parser.parseRegion(*state.addRegion()))
    return failure();
  if (keys->empty())
    return parser.emitError(keysLoc) << "expected a region with one block, taking one argument per "
                                        "field of the input";

  // The input's schema is the keys region's arguments, as for a filter; the
  // measures region is checked against it by the verifier.
  SmallVector<Type> fieldTypes(keys->front().getArgumentTypes());
  auto inputType =
      parser.getChecked<RelationType>(keysLoc, parser.getContext(), ArrayRef<Type>(fieldTypes));
  if (!inputType || parser.resolveOperand(input, inputType, state.operands))
    return failure();

  Type resultType;
  if (parser.parseColon() || parser.parseType(resultType))
    return failure();
  state.addTypes(resultType);
  return success();
}

void AggregateOp::print(OpAsmPrinter &printer) {
  printer << ' ' << getInput();
  printer.printOptionalAttrDictWithKeyword((*this)->getAttrs());
  printer << " keys ";
  printer.printRegion(getKeys());
  printer << " measures ";
  printer.printRegion(getMeasures());
  printer << " : " << getResult().getType();
}

LogicalResult AggregateOp::verify() {
  RelationType inputType = getInput().getType();
  if (failed(verifyFieldArguments(*this, getKeys().front(), inputType)) ||
      failed(verifyFieldArguments(*this, getMeasures().front(), inputType)))
    return failure();

  auto keysYieldOp = cast<YieldOp>(getKeys().front().getTerminator());
  auto measuresYieldOp = cast<YieldOp>(getMeasures().front().getTerminator());

  // Substrait emits the grouping keys first and then the measures, and so
  // does the dialect, which is what makes the result the two spliced.
  SmallVector<Type> expectedFieldTypes(keysYieldOp.getValues().getTypes());
  llvm::append_range(expectedFieldTypes, measuresYieldOp.getValues().getTypes());

  auto resultFieldTypes = getResult().getType().getFieldTypes();
  if (resultFieldTypes != ArrayRef<Type>(expectedFieldTypes))
    return emitOpError() << "expected the result to be the "
                         << counted(keysYieldOp.getValues().size(), "key") << " followed by the "
                         << counted(measuresYieldOp.getValues().size(), "measure") << ", "
                         << RelationType::get(getContext(), expectedFieldTypes) << ", got "
                         << getResult().getType();

  for (auto [position, measure] : llvm::enumerate(measuresYieldOp.getValues())) {
    if (measure.getDefiningOp<MeasureOp>())
      continue;
    InFlightDiagnostic diagnostic = measuresYieldOp.emitOpError()
                                    << "expected measure " << position
                                    << " to be the result of a meld.measure, got ";
    if (Operation *definingOp = measure.getDefiningOp())
      return diagnostic << "the result of a " << definingOp->getName();
    return diagnostic << "a field of the input";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// SortOp
//===----------------------------------------------------------------------===//

/// Parses `[asc_nulls_last, desc_nulls_first]`: one direction per sort key,
/// each written as the bare keyword it was declared with.
static ParseResult parseSortDirections(OpAsmParser &parser, ArrayAttr &directions) {
  SmallVector<Attribute> parsed;
  if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Square, [&]() -> ParseResult {
        SortDirectionAttr direction;
        if (parseEnumKeyword(
                parser, direction,
                [](StringRef keyword) { return symbolizeSortDirection(keyword); },
                "'asc_nulls_first', 'asc_nulls_last', 'desc_nulls_first' or "
                "'desc_nulls_last'"))
          return failure();
        parsed.push_back(direction);
        return success();
      }))
    return failure();

  directions = parser.getBuilder().getArrayAttr(parsed);
  return success();
}

ParseResult SortOp::parse(OpAsmParser &parser, OperationState &state) {
  RelationType inputType;
  if (parseInputAndRegion(parser, state, inputType))
    return failure();

  ArrayAttr directions;
  if (parser.parseKeyword("directions") || parseSortDirections(parser, directions))
    return failure();
  state.addAttribute(getDirectionsAttrName(state.name), directions);

  // A sort rearranges rows, not fields, so its result is its input.
  state.addTypes(inputType);
  return success();
}

void SortOp::print(OpAsmPrinter &printer) {
  printInputAndRegion(printer, *this, getInput(), getKeys(), getDirectionsAttrName().getValue());
  printer << " directions [";
  llvm::interleaveComma(getDirections().getAsRange<SortDirectionAttr>(), printer,
                        [&](SortDirectionAttr direction) {
                          printer << stringifySortDirection(direction.getValue());
                        });
  printer << ']';
}

std::optional<SmallVector<unsigned>> SortOp::getKeyFields() {
  return yieldedFieldsOf(getKeys().front());
}

LogicalResult SortOp::verify() {
  Block &block = getKeys().front();
  if (failed(verifyFieldArguments(*this, block, getInput().getType())))
    return failure();

  auto yieldOp = cast<YieldOp>(block.getTerminator());
  // A sort by nothing is not an order: it names no comparison, so every
  // arrangement of the rows satisfies it.
  if (yieldOp.getValues().empty())
    return yieldOp.emitOpError() << "expected a sort to order by at least one key, got none";

  if (getDirections().size() != yieldOp.getValues().size())
    return emitOpError() << "expected one direction per key, got "
                         << counted(getDirections().size(), "direction") << " for "
                         << counted(yieldOp.getValues().size(), "key");

  for (auto [position, key] : llvm::enumerate(yieldOp.getValues())) {
    Type keyType = key.getType();
    if (!isFieldType(keyType))
      return yieldOp.emitOpError() << "expected key " << position
                                   << " to be a scalar value, optionally nullable, got " << keyType;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// FetchOp
//===----------------------------------------------------------------------===//

/// Parses a fetch's count: a number of rows, or `all` for the count that
/// keeps every row after the offset.
static ParseResult parseFetchCount(OpAsmParser &parser, IntegerAttr &count) {
  if (succeeded(parser.parseOptionalKeyword("all"))) {
    count = parser.getBuilder().getI64IntegerAttr(FetchOp::allRows);
    return success();
  }

  SMLoc loc = parser.getCurrentLocation();
  int64_t rows = 0;
  if (parser.parseInteger(rows))
    return failure();
  // `all` is the only count that is not a number of rows, so a negative
  // number is a count spelled the way it is held rather than the way it
  // is written.
  if (rows < 0)
    return parser.emitError(loc) << "expected a count of no rows or more, or 'all', got " << rows;

  count = parser.getBuilder().getI64IntegerAttr(rows);
  return success();
}

static void printFetchCount(OpAsmPrinter &printer, Operation *, IntegerAttr count) {
  if (count.getInt() == FetchOp::allRows) {
    printer << "all";
    return;
  }
  printer << count.getInt();
}

//===----------------------------------------------------------------------===//
// IfThenOp
//===----------------------------------------------------------------------===//

ParseResult IfThenOp::parse(OpAsmParser &parser, OperationState &state) {
  if (parser.parseOptionalAttrDictWithKeyword(state.attributes))
    return failure();

  // A condition, then its value, for as many clauses as are written, and the
  // else arm last.
  do {
    if (parser.parseRegion(*state.addRegion()) || parser.parseKeyword("then") ||
        parser.parseRegion(*state.addRegion()))
      return failure();
    if (parser.parseKeyword("else"))
      return failure();
  } while (succeeded(parser.parseOptionalKeyword("if")));

  SMLoc otherwiseLoc = parser.getCurrentLocation();
  Region *otherwise = state.addRegion();
  if (parser.parseRegion(*otherwise))
    return failure();

  // The operation's type is the one the else arm yields, so an else arm that
  // yields nothing recognisable leaves nothing to call the result.
  if (otherwise->empty() || otherwise->front().empty())
    return parser.emitError(otherwiseLoc) << "expected the else arm to yield one value";
  auto yieldOp = dyn_cast<YieldOp>(otherwise->front().back());
  if (!yieldOp || yieldOp.getValues().size() != 1)
    return parser.emitError(otherwiseLoc) << "expected the else arm to yield one value";

  state.addTypes(yieldOp.getValues().front().getType());
  return success();
}

void IfThenOp::print(OpAsmPrinter &printer) {
  printer.printOptionalAttrDictWithKeyword((*this)->getAttrs());
  for (unsigned clause = 0, clauses = getNumClauses(); clause < clauses; ++clause) {
    printer << (clause == 0 ? " " : " else if ");
    printer.printRegion(getCondition(clause));
    printer << " then ";
    printer.printRegion(getValue(clause));
  }
  printer << " else ";
  printer.printRegion(getOtherwise());
}

/// The type `region` yields, when it yields exactly one value. `expectation`
/// completes "expected ..." in the error, as "a clause to yield exactly one
/// condition".
static FailureOr<Type> getYieldedType(Region &region, const Twine &expectation) {
  auto yieldOp = cast<YieldOp>(region.front().getTerminator());
  if (yieldOp.getValues().size() != 1) {
    yieldOp.emitOpError() << "expected " << expectation << ", got "
                          << counted(yieldOp.getValues().size(), "value");
    return failure();
  }
  return yieldOp.getValues().front().getType();
}

LogicalResult IfThenOp::verify() {
  size_t numArms = getArms().size();
  if (numArms < 3 || numArms % 2 == 0)
    return emitOpError() << "expected a condition and a value for each clause and a value "
                            "for else, which is an odd number of at least three, got "
                         << counted(numArms, "region");

  Type resultType = getResult().getType();
  for (unsigned clause = 0, clauses = getNumClauses(); clause < clauses; ++clause) {
    auto conditionType =
        getYieldedType(getCondition(clause), "a clause to yield exactly one condition");
    if (failed(conditionType))
      return failure();
    if (!isConditionType(*conditionType))
      return emitOpError() << "expected the condition of clause " << clause
                           << " to be of type i1 or !meld.nullable<i1>, got " << *conditionType;

    auto valueType = getYieldedType(getValue(clause), "a clause to yield exactly one value");
    if (failed(valueType))
      return failure();
    if (*valueType != resultType)
      return emitOpError() << "expected clause " << clause << " to yield " << resultType
                           << ", the type of the operation, got " << *valueType;
  }

  auto otherwiseType = getYieldedType(getOtherwise(), "the else arm to yield exactly one value");
  if (failed(otherwiseType))
    return failure();
  if (*otherwiseType != resultType)
    return emitOpError() << "expected the else arm to yield " << resultType
                         << ", the type of the operation, got " << *otherwiseType;
  return success();
}

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "meld/Dialect/Meld/IR/MeldOps.cpp.inc"

void MeldDialect::registerOps() {
  addOperations<
#define GET_OP_LIST
#include "meld/Dialect/Meld/IR/MeldOps.cpp.inc"
      >();
}
