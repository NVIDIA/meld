//===- CudfRunner.cpp - Running a plan through cuDF ------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/CudfRunner.h"

#if MELD_ENABLE_CUDF

#include "meld/Dialect/Meld/IR/MeldOps.h"
#include "meld/Execution/AnswerDecode.h"
#include "meld/Execution/AnswerOrdering.h"
#include "meld/Execution/ArrowTable.h"
#include "meld/Support/Fatal.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

#include <arrow/api.h>
#include <arrow/c/bridge.h>

#include <cudf/aggregation.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/interop.hpp>
#include <cudf/join/join.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reshape.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/wrappers/durations.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

using namespace mlir;
using namespace mlir::meld;

namespace {

namespace ast = cudf::ast;

//===----------------------------------------------------------------------===//
// Arrow and cuDF
//===----------------------------------------------------------------------===//

/// Moves `table` onto the GPU as a cuDF table.
///
/// The two libraries meet over Arrow's C data interface, which is what
/// both of them speak and neither of them owns, so nothing here has to
/// know how the other lays a column out.
arrow::Result<std::unique_ptr<cudf::table>> toCudf(const arrow::Table &table) {
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> contiguous, table.CombineChunks());
  arrow::TableBatchReader reader(*contiguous);
  std::shared_ptr<arrow::RecordBatch> batch;
  ARROW_RETURN_NOT_OK(reader.ReadNext(&batch));
  if (!batch) {
    // An empty table has no batch to export, and cuDF still needs columns
    // of the right types to run over.
    ARROW_ASSIGN_OR_RAISE(batch, arrow::RecordBatch::MakeEmpty(contiguous->schema()));
  }

  ArrowSchema schema{};
  ArrowArray array{};
  ARROW_RETURN_NOT_OK(arrow::ExportRecordBatch(*batch, &array, &schema));

  ArrowDeviceArray deviceArray{};
  deviceArray.array = array;
  deviceArray.device_id = -1;
  deviceArray.device_type = ARROW_DEVICE_CPU;

  std::unique_ptr<cudf::table> result;
  try {
    result = cudf::from_arrow_host(&schema, &deviceArray);
  } catch (const std::exception &error) {
    if (array.release)
      array.release(&array);
    if (schema.release)
      schema.release(&schema);
    return arrow::Status::ExecutionError("cuDF could not read the input: ", error.what());
  }
  if (array.release)
    array.release(&array);
  if (schema.release)
    schema.release(&schema);
  return result;
}

/// Brings `view` back as an Arrow table shaped the way the plan promised.
arrow::Result<std::shared_ptr<arrow::Table>> toArrow(cudf::table_view view,
                                                     const std::shared_ptr<arrow::Schema> &schema) {
  std::vector<cudf::column_metadata> metadata;
  for (const auto &field : schema->fields())
    metadata.emplace_back(field->name());

  cudf::unique_schema_t cudfSchema = cudf::to_arrow_schema(view, metadata);
  cudf::unique_device_array_t cudfArray = cudf::to_arrow_host(view);

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::RecordBatch> batch,
                        arrow::ImportRecordBatch(&cudfArray->array, cudfSchema.get()));

  // cuDF reports a column as nullable when it has room for nulls; the plan
  // says whether it may have them. Both describe the same values, so the
  // plan's schema is the one kept, once the types have been checked.
  arrow::ArrayVector columns;
  for (auto [index, field] : llvm::enumerate(schema->fields())) {
    auto column = batch->column(index);
    if (!column->type()->Equals(field->type()))
      return arrow::Status::TypeError("cuDF answered '", field->name(), "' as ",
                                      column->type()->ToString(), " where the plan says ",
                                      field->type()->ToString());
    if (!field->nullable() && column->null_count() != 0)
      return arrow::Status::Invalid("cuDF answered '", field->name(),
                                    "' with nulls where the plan promised "
                                    "none");
    columns.push_back(std::move(column));
  }
  return arrow::Table::Make(schema, columns, batch->num_rows());
}

//===----------------------------------------------------------------------===//
// Expressions
//===----------------------------------------------------------------------===//

/// Builds cuDF's expression trees out of Meld's.
///
/// The two are close enough to map node for node: cuDF evaluates an
/// expression over a table in one pass, which is the same fusion Meld's
/// own lowering does, reached by describing the expression rather than
/// generating it.
class TreeBuilder {
public:
  TreeBuilder(SymbolTable &planSymbols, const DictionaryMap &dictionaries)
      : planSymbols_(planSymbols), dictionaries_(dictionaries) {}

  /// Builds every expression `region` yields, over the columns of the
  /// table it reads. The results point into this builder and last as long
  /// as it does.
  FailureOr<SmallVector<const ast::expression *>> build(Region &region);

  /// Builds `region` and returns the expression for `wanted`, one of the
  /// values it computes along the way. An aggregate's measures region
  /// yields the measures rather than what they are over, so what a
  /// measure reduces has to be asked for by name.
  FailureOr<const ast::expression *> buildValue(Region &region, Value wanted);

private:
  /// Builds the operations of `region`, binding its arguments to the
  /// columns of the table it reads.
  LogicalResult populate(Region &region);

  FailureOr<const ast::expression *> buildOp(Operation *op);
  FailureOr<const ast::expression *> buildCall(CallOp callOp);
  FailureOr<const ast::expression *> buildCast(CastOp castOp);
  FailureOr<const ast::expression *> buildLiteral(LiteralOp literalOp);

  /// Keeps a scalar alive for as long as the expression pointing at it.
  /// cuDF's literals borrow their values rather than holding them.
  template <typename T> const ast::literal &literalOf(T value) {
    auto scalar = std::make_unique<cudf::numeric_scalar<T>>(value);
    auto &reference = *scalar;
    scalars_.push_back(std::move(scalar));
    return tree_.push(ast::literal(reference));
  }

  const ast::literal &dateLiteralOf(int32_t days) {
    // cuDF stores dates as a timestamp at day resolution.
    auto scalar = std::make_unique<cudf::timestamp_scalar<cudf::timestamp_D>>(
        cudf::duration_D{days}, /*is_valid=*/true);
    auto &reference = *scalar;
    scalars_.push_back(std::move(scalar));
    return tree_.push(ast::literal(reference));
  }

  ast::tree tree_;
  std::vector<std::unique_ptr<cudf::scalar>> scalars_;
  SymbolTable &planSymbols_;
  const DictionaryMap &dictionaries_;
  DenseMap<Value, const ast::expression *> bindings_;
};

FailureOr<const ast::expression *> TreeBuilder::buildLiteral(LiteralOp literalOp) {
  Attribute value = literalOp.getValue();
  if (auto floatValue = dyn_cast<FloatAttr>(value)) {
    Type type = floatValue.getType();
    if (type.isF64())
      return &literalOf<double>(floatValue.getValueAsDouble());
    if (type.isF32())
      return &literalOf<float>(static_cast<float>(floatValue.getValueAsDouble()));
  }
  if (auto intValue = dyn_cast<IntegerAttr>(value)) {
    unsigned width = cast<IntegerType>(intValue.getType()).getWidth();
    int64_t raw = intValue.getValue().getSExtValue();
    switch (width) {
    case 1:
      return &literalOf<bool>(raw != 0);
    case 8:
      return &literalOf<int8_t>(static_cast<int8_t>(raw));
    case 16:
      return &literalOf<int16_t>(static_cast<int16_t>(raw));
    case 32:
      return &literalOf<int32_t>(static_cast<int32_t>(raw));
    case 64:
      return &literalOf<int64_t>(raw);
    default:
      break;
    }
  }
  if (auto dateValue = dyn_cast<DateAttr>(value))
    return &dateLiteralOf(dateValue.getDays());
  // A string is a code of the domain it is compared against, and an
  // integer to cuDF from there on. One the dictionary does not hold gets
  // `notInDictionary`, which no code equals.
  if (auto text = dyn_cast<StringConstantAttr>(value)) {
    StringRef domain = domainOfStringConstant(literalOp.getResult());
    if (domain.empty())
      return literalOp.emitError()
             << "a string compared against nothing stored as codes, so it is of no domain";
    auto dictionary = dictionaries_.find(domain);
    if (dictionary == dictionaries_.end())
      return literalOp.emitError() << "no dictionary bound to domain '" << domain << "'";
    return &literalOf<int32_t>(dictionary->second->encode(text.getValue()));
  }
  return literalOp.emitError() << "cuDF has no literal of type " << literalOp.getResult().getType();
}

FailureOr<const ast::expression *> TreeBuilder::buildCall(CallOp callOp) {
  auto functionOp = planSymbols_.lookup<FunctionOp>(callOp.getCallee());
  if (!functionOp)
    return callOp.emitError() << "callee is not declared in this plan";

  StringRef key = functionOp.getName();
  StringRef name = key.take_front(key.find(':'));

  // cuDF wraps a decimal result typed narrower than it can come to, which
  // cannot be ruled out for one with no bound.
  auto decimals = llvm::map_to_vector(callOp.getArguments(), [](Value operand) {
    return dyn_cast<DecimalType>(valueTypeOf(operand.getType()));
  });
  if (auto result = dyn_cast<DecimalType>(valueTypeOf(callOp.getResult().getType()));
      result && llvm::all_of(decimals, [](DecimalType type) { return bool(type); })) {
    std::optional<unsigned> exact = DecimalType::exactPrecisionOf(name, decimals);
    if (!exact || *exact > result.getPrecision())
      return callOp.emitError() << "cuDF does not check '" << name << "' to " << result
                                << " for overflow";
  }
  // And it wraps an integer one.
  if (auto result = dyn_cast<IntegerType>(valueTypeOf(callOp.getResult().getType()));
      result && (name == "add" || name == "subtract" || name == "multiply"))
    return callOp.emitError() << "cuDF does not check '" << name << "' to " << result
                              << " for overflow";

  auto arguments = llvm::map_to_vector(callOp.getArguments(),
                                       [&](Value operand) { return bindings_.lookup(operand); });

  auto wrongArity = [&](unsigned expected) {
    return callOp.emitError() << "'" << name << "' takes " << expected << " arguments, got "
                              << arguments.size();
  };
  auto binary = [&](ast::ast_operator op) -> const ast::expression * {
    return &tree_.push(ast::operation(op, *arguments[0], *arguments[1]));
  };

  static const llvm::StringMap<ast::ast_operator> strictBinary = {
      {"add", ast::ast_operator::ADD},      {"subtract", ast::ast_operator::SUB},
      {"multiply", ast::ast_operator::MUL}, {"divide", ast::ast_operator::DIV},
      {"equal", ast::ast_operator::EQUAL},  {"not_equal", ast::ast_operator::NOT_EQUAL},
      {"lt", ast::ast_operator::LESS},      {"lte", ast::ast_operator::LESS_EQUAL},
      {"gt", ast::ast_operator::GREATER},   {"gte", ast::ast_operator::GREATER_EQUAL},
  };
  if (auto found = strictBinary.find(name); found != strictBinary.end()) {
    if (arguments.size() != 2)
      return wrongArity(2);
    return binary(found->second);
  }

  // Substrait's `between` is inclusive at both ends and strict in all
  // three arguments, which is LOGICAL_AND rather than NULL_LOGICAL_AND:
  // cuDF's plain conjunction is the one that propagates a NULL.
  if (name == "between") {
    if (arguments.size() != 3)
      return wrongArity(3);
    const ast::expression &atLeast =
        tree_.push(ast::operation(ast::ast_operator::GREATER_EQUAL, *arguments[0], *arguments[1]));
    const ast::expression &atMost =
        tree_.push(ast::operation(ast::ast_operator::LESS_EQUAL, *arguments[0], *arguments[2]));
    return &tree_.push(ast::operation(ast::ast_operator::LOGICAL_AND, atLeast, atMost));
  }

  if (name == "not") {
    if (arguments.size() != 1)
      return wrongArity(1);
    return &tree_.push(ast::operation(ast::ast_operator::NOT, *arguments[0]));
  }

  if (name == "is_null" || name == "is_not_null") {
    if (arguments.size() != 1)
      return wrongArity(1);
    const ast::expression &isNull =
        tree_.push(ast::operation(ast::ast_operator::IS_NULL, *arguments[0]));
    if (name == "is_null")
      return &isNull;
    return &tree_.push(ast::operation(ast::ast_operator::NOT, isNull));
  }

  // `and` and `or` are the ones that are not strict, and cuDF spells
  // three-valued logic with the NULL_ prefix: a false beside a NULL
  // settles a conjunction, and cuDF knows it.
  if (name == "and" || name == "or") {
    if (arguments.empty())
      return callOp.emitError() << "'" << name << "' takes at least one argument, got none";
    ast::ast_operator op =
        name == "and" ? ast::ast_operator::NULL_LOGICAL_AND : ast::ast_operator::NULL_LOGICAL_OR;
    const ast::expression *result = arguments.front();
    for (const ast::expression *next : ArrayRef(arguments).drop_front())
      result = &tree_.push(ast::operation(op, *result, *next));
    return result;
  }

  return callOp.emitError() << "cuDF has no expression for the function '" << key << "'";
}

FailureOr<const ast::expression *> TreeBuilder::buildCast(CastOp castOp) {
  const ast::expression *input = bindings_.lookup(castOp.getInput());
  Type to = castOp.getResult().getType();
  if (auto nullableType = dyn_cast<NullableType>(to))
    to = nullableType.getValueType();

  // cuDF's AST casts to these three and no others, so a cast it cannot
  // make is reported rather than approximated.
  if (to.isF64())
    return &tree_.push(ast::operation(ast::ast_operator::CAST_TO_FLOAT64, *input));
  if (to.isSignlessInteger(64))
    return &tree_.push(ast::operation(ast::ast_operator::CAST_TO_INT64, *input));

  return castOp.emitError() << "cuDF has no cast to " << to;
}

FailureOr<const ast::expression *> TreeBuilder::buildOp(Operation *op) {
  if (auto literalOp = dyn_cast<LiteralOp>(op))
    return buildLiteral(literalOp);
  if (auto callOp = dyn_cast<CallOp>(op))
    return buildCall(callOp);
  if (auto castOp = dyn_cast<CastOp>(op))
    return buildCast(castOp);

  // A typed NULL and a conditional both need a value cuDF's AST cannot
  // name: it has no null literal, and its operations take two operands at
  // most, so there is nowhere to put a three-armed `if`.
  return op->emitError() << "cuDF has no expression for this operation";
}

LogicalResult TreeBuilder::populate(Region &region) {
  Block &block = region.front();

  // A field of the row being read is a column of the table being read,
  // and in the same place: the region's arguments are the columns of what
  // it reads, in order.
  for (auto [index, argument] : llvm::enumerate(block.getArguments()))
    bindings_[argument] = &tree_.push(ast::column_reference(static_cast<cudf::size_type>(index)));

  for (Operation &op : block) {
    // A measure is not an expression but a reduction of one, and is
    // handled where the reductions are.
    if (isa<YieldOp, MeasureOp>(op))
      continue;

    auto built = buildOp(&op);
    if (failed(built))
      return failure();
    bindings_[op.getResult(0)] = *built;
  }
  return success();
}

FailureOr<SmallVector<const ast::expression *>> TreeBuilder::build(Region &region) {
  if (failed(populate(region)))
    return failure();
  auto yieldOp = cast<YieldOp>(region.front().getTerminator());
  return llvm::map_to_vector(yieldOp.getValues(),
                             [&](Value yielded) { return bindings_.lookup(yielded); });
}

FailureOr<const ast::expression *> TreeBuilder::buildValue(Region &region, Value wanted) {
  if (failed(populate(region)))
    return failure();
  const ast::expression *found = bindings_.lookup(wanted);
  assert(found && "a value the region computes has an expression");
  return found;
}

//===----------------------------------------------------------------------===//
// The pipeline
//===----------------------------------------------------------------------===//

/// A relation as cuDF holds it: its columns, and how many rows it has.
/// cuDF counts a table's rows by its first column, so a table of no
/// columns, which is what COUNT(*) reads, has its rows counted here.
struct Rows {
  std::unique_ptr<cudf::table> table;
  int64_t count = 0;
};

/// Works out the rows of a relation the way the plan computes them, one
/// cuDF call to a relational operation, from the scans up.
class RelationRunner {
public:
  RelationRunner(RootOp rootOp, SymbolTable &planSymbols, const DictionaryMap &dictionaries,
                 const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables)
      : planSymbols_(planSymbols), dictionaries_(dictionaries), tables_(tables) {
    for (EquiJoin &join : equiJoinsOf(rootOp))
      equiJoins_.try_emplace(join.joinOp, std::move(join));
  }

  FailureOr<Rows> run(Value relation);

private:
  FailureOr<Rows> scan(NamedTableOp scanOp);
  FailureOr<Rows> filter(FilterOp filterOp, Rows input);
  FailureOr<Rows> project(ProjectOp projectOp, Rows input);
  FailureOr<Rows> pair(CrossJoinOp joinOp);
  FailureOr<Rows> join(const EquiJoin &join);

  SymbolTable &planSymbols_;
  const DictionaryMap &dictionaries_;
  const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables_;
  /// The filters that narrow a pairing by key, which cuDF answers with a
  /// hash join rather than a cartesian product.
  DenseMap<Operation *, EquiJoin> equiJoins_;
};

FailureOr<Rows> RelationRunner::run(Value relation) {
  Operation *definingOp = relation.getDefiningOp();
  if (!definingOp)
    return emitError(relation.getLoc()) << "the relation is not computed by any operation";

  if (auto scanOp = dyn_cast<NamedTableOp>(definingOp))
    return scan(scanOp);

  if (auto filterOp = dyn_cast<FilterOp>(definingOp)) {
    if (auto equiJoin = equiJoins_.find(filterOp); equiJoin != equiJoins_.end())
      return join(equiJoin->second);
    auto input = run(filterOp.getInput());
    if (failed(input))
      return failure();
    return filter(filterOp, std::move(*input));
  }

  if (auto projectOp = dyn_cast<ProjectOp>(definingOp)) {
    auto input = run(projectOp.getInput());
    if (failed(input))
      return failure();
    return project(projectOp, std::move(*input));
  }

  if (auto joinOp = dyn_cast<CrossJoinOp>(definingOp))
    return pair(joinOp);

  // An aggregation is reached here only when something between it and
  // the yield kept it from being the root's own: a projection over the
  // groups that computes rather than chooses, or a filter over them.
  // Either is a second pass, and cuDF is not asked for one.
  if (isa<AggregateOp>(definingOp))
    return definingOp->emitError() << "multiple steps not supported yet";
  return definingOp->emitError() << "cuDF has no operation for this relational operation";
}

FailureOr<Rows> RelationRunner::scan(NamedTableOp scanOp) {
  std::string name;
  llvm::raw_string_ostream stream(name);
  llvm::interleave(
      scanOp.getTable().getAsValueRange<StringAttr>(), stream,
      [&](StringRef part) { stream << part; }, ".");
  auto table = tables_.find(name);
  if (table == tables_.end())
    fatal(Twine("no table bound to '") + name + "'");
  // The bound table covers every root that names it, so this scan's own
  // columns are picked out of it, in the order it reads them.
  const auto scanned = llvm::to_vector(scanOp.getColumns().getAsValueRange<StringAttr>());
  const auto schema = toArrowSchema(scanOp.getResult().getType(), scanned);
  if (!schema.ok())
    return scanOp.emitError() << "the table has no Arrow schema: " << schema.status().message();
  const auto read = selectColumns(*table->second, *schema, Twine("table '") + name + "'");
  // cuDF works on whole columns, so the table goes over whole. What
  // Meld's own backends gain from splitting a table into fragments, cuDF
  // finds inside its kernels instead.
  auto input = toCudf(*read);
  if (!input.ok())
    return scanOp.emitError() << input.status().message();
  return Rows{std::move(*input), read->num_rows()};
}

FailureOr<Rows> RelationRunner::filter(FilterOp filterOp, Rows input) {
  // What cuDF computes over a table is as long as its columns, and over
  // none it would not know how many rows to compute for.
  if (input.table->num_columns() == 0)
    return filterOp.emitError() << "filter over a table with no columns not supported";
  TreeBuilder builder(planSymbols_, dictionaries_);
  const auto condition = builder.build(filterOp.getCondition());
  if (failed(condition))
    return failure();
  // A row is kept when the condition is true, and cuDF drops a row whose
  // mask is NULL, which is what a NULL condition should do.
  const auto mask = cudf::compute_column(input.table->view(), *condition->front());
  auto kept = cudf::apply_retention_mask(input.table->view(), mask->view());
  int64_t count = kept->num_rows();
  return Rows{std::move(kept), count};
}

FailureOr<Rows> RelationRunner::project(ProjectOp projectOp, Rows input) {
  Block &expressionsBlock = projectOp.getExpressions().front();
  if (input.table->num_columns() == 0 &&
      !cast<YieldOp>(expressionsBlock.getTerminator()).getValues().empty())
    return projectOp.emitError() << "project over a table with no columns not supported";
  TreeBuilder builder(planSymbols_, dictionaries_);
  auto expressions = builder.build(projectOp.getExpressions());
  if (failed(expressions))
    return failure();
  std::vector<std::unique_ptr<cudf::column>> projected;
  for (const ast::expression *expression : *expressions)
    projected.push_back(cudf::compute_column(input.table->view(), *expression));
  return Rows{std::make_unique<cudf::table>(std::move(projected)), input.count};
}

/// The columns of `left` followed by those of `right`, which is how a
/// pairing lays out its rows.
std::unique_ptr<cudf::table> sideBySide(std::unique_ptr<cudf::table> left,
                                        std::unique_ptr<cudf::table> right) {
  auto columns = left->release();
  for (auto &column : right->release())
    columns.push_back(std::move(column));
  return std::make_unique<cudf::table>(std::move(columns));
}

FailureOr<Rows> RelationRunner::pair(CrossJoinOp joinOp) {
  const auto left = run(joinOp.getLeft());
  if (failed(left))
    return failure();
  const auto right = run(joinOp.getRight());
  if (failed(right))
    return failure();

  // cuDF indexes a column's rows with its size type, so a pairing that
  // makes more rows than that holds is refused rather than left to wrap.
  int64_t count = 0;
  if (__builtin_mul_overflow(left->count, right->count, &count) ||
      count > std::numeric_limits<cudf::size_type>::max())
    return joinOp.emitError() << "the pairing of " << left->count << " rows with " << right->count
                              << " makes more rows than a cuDF column holds";

  // Every row of the left against every row of the right, the left
  // outside and the right inside, which is the order cuDF pairs them in
  // and the order the loop nest of Meld's own units does. A side of no
  // columns contributes only its count: the other side's rows are
  // repeated that many times, in the same nesting.
  cudf::table_view leftView = left->table->view();
  cudf::table_view rightView = right->table->view();
  std::unique_ptr<cudf::table> paired;
  if (leftView.num_columns() == 0 && rightView.num_columns() == 0)
    paired = std::make_unique<cudf::table>();
  else if (leftView.num_columns() == 0)
    paired = cudf::tile(rightView, static_cast<cudf::size_type>(left->count));
  else if (rightView.num_columns() == 0)
    paired = cudf::repeat(leftView, static_cast<cudf::size_type>(right->count));
  else
    paired = cudf::cross_join(leftView, rightView);
  return Rows{std::move(paired), count};
}

FailureOr<Rows> RelationRunner::join(const EquiJoin &join) {
  auto filterOp = cast<FilterOp>(join.joinOp);
  auto joinOp = filterOp.getInput().getDefiningOp<CrossJoinOp>();
  const auto left = run(joinOp.getLeft());
  if (failed(left))
    return failure();
  const auto right = run(joinOp.getRight());
  if (failed(right))
    return failure();

  cudf::table_view leftView = left->table->view();
  cudf::table_view rightView = right->table->view();
  std::vector<cudf::size_type> probeColumns(join.probeFields.begin(), join.probeFields.end());
  std::vector<cudf::size_type> buildColumns(join.buildColumns.begin(), join.buildColumns.end());

  // An equality with a NULL on either side is NULL, and a NULL condition
  // drops the pair, so a NULL key pairs with nothing, another NULL
  // included.
  auto [leftIndices, rightIndices] = cudf::inner_join(
      leftView.select(probeColumns), rightView.select(buildColumns), cudf::null_equality::UNEQUAL);

  // cuDF answers with the pairs in whatever order its table found them.
  // Ordered by the left row and then the right, they are each probing row
  // in turn with its partners in the order the build side was read, which
  // is the order Meld's own units answer in.
  cudf::table_view indices(
      {cudf::column_view(cudf::device_span<cudf::size_type const>(*leftIndices)),
       cudf::column_view(cudf::device_span<cudf::size_type const>(*rightIndices))});
  const auto ordered = cudf::sort(indices);

  auto paired = sideBySide(
      cudf::gather(leftView, ordered->get_column(0).view(), cudf::out_of_bounds_policy::DONT_CHECK),
      cudf::gather(rightView, ordered->get_column(1).view(),
                   cudf::out_of_bounds_policy::DONT_CHECK));
  int64_t count = paired->num_rows();

  // The keys only say which pairs to look at. The condition is the whole
  // of what decides one, and may ask for more than the keys agreeing.
  return filter(filterOp, Rows{std::move(paired), count});
}

//===----------------------------------------------------------------------===//
// Ordering
//===----------------------------------------------------------------------===//

/// Which way `direction` compares values, as cuDF says it.
cudf::order columnOrderOf(SortDirection direction) {
  return isDescending(direction) ? cudf::order::DESCENDING : cudf::order::ASCENDING;
}

/// Where `direction` puts NULL, as cuDF says it.
///
/// cuDF's null order is how a NULL compares with a value and not which
/// end of the column it comes out at: `BEFORE` makes a NULL the smaller,
/// and a descending sort then answers with the greatest first and the
/// NULLs last. SQL's NULLS FIRST is the end it comes out at, whichever
/// way the values go, so a descending key asks cuDF for the opposite of
/// what it reads like.
cudf::null_order nullOrderOf(SortDirection direction) {
  bool nullIsSmaller = putsNullsFirst(direction) != isDescending(direction);
  return nullIsSmaller ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
}

/// `table` in the order `ordering` asks for and cut down to the window it
/// asks for, with the sorted rows left in `sorted` for the view returned
/// to point into.
///
/// cuDF gives every key its own null precedence, which is what SQL and
/// Substrait say and more than Arrow's own sort takes, so the keys go
/// across one for one. The sort is the stable one because the answer
/// should not turn on how rows the order leaves equal happened to arrive.
cudf::table_view windowOfOrdered(cudf::table_view table, const Ordering &ordering,
                                 std::unique_ptr<cudf::table> &sorted) {
  for (const OrderingStage &stage : ordering) {
    if (stage.orders()) {
      std::vector<cudf::size_type> keyColumns;
      std::vector<cudf::order> columnOrder;
      std::vector<cudf::null_order> nullPrecedence;
      for (const SortKey &key : stage.keys) {
        keyColumns.push_back(static_cast<cudf::size_type>(key.column));
        columnOrder.push_back(columnOrderOf(key.direction));
        nullPrecedence.push_back(nullOrderOf(key.direction));
      }
      sorted =
          cudf::stable_sort_by_key(table, table.select(keyColumns), columnOrder, nullPrecedence);
      table = sorted->view();
    }

    if (stage.takesEveryRow())
      continue;

    // An offset past the last row leaves nothing, which is a page beyond
    // the end of the answer and not an error, and a count is the most a
    // fetch keeps rather than a number of rows it promises.
    int64_t rows = table.num_rows();
    auto skipped = static_cast<cudf::size_type>(std::min(stage.offset, rows));
    int64_t left = rows - skipped;
    auto kept = static_cast<cudf::size_type>(
        stage.count == FetchOp::allRows ? left : std::min(stage.count, left));
    table = cudf::slice(table, {skipped, skipped + kept}).front();
  }
  return table;
}

/// How cuDF names the type a field is held in.
FailureOr<cudf::data_type> cudfType(Operation *op, Type fieldType) {
  if (auto nullableType = dyn_cast<NullableType>(fieldType))
    fieldType = nullableType.getValueType();

  if (fieldType.isF64())
    return cudf::data_type(cudf::type_id::FLOAT64);
  if (fieldType.isF32())
    return cudf::data_type(cudf::type_id::FLOAT32);
  if (isa<DateType>(fieldType))
    return cudf::data_type(cudf::type_id::TIMESTAMP_DAYS);
  if (isa<DictStringType>(fieldType))
    return cudf::data_type(cudf::type_id::INT32);
  // cuDF's scale is the power of ten the unscaled value is multiplied by,
  // so two digits after the point is a scale of -2.
  if (auto decimalType = dyn_cast<DecimalType>(fieldType)) {
    unsigned width = decimalType.getStorageWidth();
    return cudf::data_type(width == 32   ? cudf::type_id::DECIMAL32
                           : width == 64 ? cudf::type_id::DECIMAL64
                                         : cudf::type_id::DECIMAL128,
                           -static_cast<int32_t>(decimalType.getScale()));
  }
  if (auto intType = dyn_cast<IntegerType>(fieldType)) {
    switch (intType.getWidth()) {
    case 1:
      return cudf::data_type(cudf::type_id::BOOL8);
    case 8:
      return cudf::data_type(cudf::type_id::INT8);
    case 16:
      return cudf::data_type(cudf::type_id::INT16);
    case 32:
      return cudf::data_type(cudf::type_id::INT32);
    case 64:
      return cudf::data_type(cudf::type_id::INT64);
    default:
      break;
    }
  }
  return op->emitError() << "cuDF has no type for " << fieldType;
}

/// Reduces `column` the way `measureOp` asks, as a column of one row.
FailureOr<std::unique_ptr<cudf::column>> reduceColumn(MeasureOp measureOp, StringRef name,
                                                      cudf::column_view column,
                                                      cudf::data_type resultType, int64_t rows) {
  if (measureOp.getInvocation() == AggregateInvocation::Distinct)
    return measureOp.emitError() << "cuDF is not asked for a distinct "
                                    "aggregate yet";

  // A count is not a reduction: cuDF already knows how many rows a column
  // has and how many of them are null, so counting is subtraction.
  if (name == "count") {
    int64_t counted = measureOp.getArguments().empty() ? rows : column.size() - column.null_count();
    cudf::numeric_scalar<int64_t> value(counted);
    return cudf::make_column_from_scalar(value, 1);
  }

  std::unique_ptr<cudf::reduce_aggregation> aggregation;
  if (name == "sum")
    aggregation = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
  else if (name == "min")
    aggregation = cudf::make_min_aggregation<cudf::reduce_aggregation>();
  else if (name == "max")
    aggregation = cudf::make_max_aggregation<cudf::reduce_aggregation>();
  // An average is a reduction here and nothing more. Meld's own units are
  // asked for the sum and the count instead, because a call of one sees
  // only its own fragments and an average does not fold into itself; cuDF
  // is handed the whole column at once, so there is nothing to fold and
  // nothing to desugar.
  else if (name == "avg")
    aggregation = cudf::make_mean_aggregation<cudf::reduce_aggregation>();
  else
    return measureOp.emitError() << "cuDF has no reduction for the aggregate function '" << name
                                 << "'";

  // cuDF's mean answers in a floating-point type whatever it averaged, so
  // an average into a narrower type is reduced in an fp64 and narrowed
  // after. That is the last step a unit's average takes too, and for the
  // same reason: the quotient has to be arrived at in a type wide enough
  // to hold it before it is put in the type the plan asked for.
  cudf::data_type reductionType = resultType;
  if (name == "avg")
    reductionType = cudf::data_type(cudf::type_id::FLOAT64);

  auto reduced = cudf::reduce(column, *aggregation, reductionType);
  // A reduction over no values answers with a scalar that is not valid,
  // which is a NULL: a sum of nothing is not zero.
  auto answer = cudf::make_column_from_scalar(*reduced, 1);
  if (reductionType == resultType)
    return answer;
  return cudf::cast(answer->view(), resultType);
}

/// The aggregate function `measureOp` calls, by its name and without its
/// signature.
FailureOr<StringRef> measureNameOf(MeasureOp measureOp, SymbolTable &planSymbols) {
  auto functionOp = planSymbols.lookup<FunctionOp>(measureOp.getCallee());
  if (!functionOp)
    return measureOp.emitError() << "callee is not declared in this plan";
  StringRef key = functionOp.getName();
  return key.take_front(key.find(':'));
}

/// What `measureOp` folds, evaluated over `table`, or null for `count()`.
FailureOr<std::unique_ptr<cudf::column>>
measureArgumentOf(AggregateOp aggregateOp, MeasureOp measureOp, SymbolTable &planSymbols,
                  const DictionaryMap &dictionaries, cudf::table_view table) {
  if (measureOp.getArguments().empty())
    return std::unique_ptr<cudf::column>();
  TreeBuilder builder(planSymbols, dictionaries);
  const auto argument =
      builder.buildValue(aggregateOp.getMeasures(), measureOp.getArguments().front());
  if (failed(argument))
    return failure();
  return cudf::compute_column(table, **argument);
}

/// The aggregation cuDF folds a group's values with to answer `name`.
FailureOr<std::unique_ptr<cudf::groupby_aggregation>> groupAggregationOf(MeasureOp measureOp,
                                                                         StringRef name) {
  // `count()` counts a group's rows and `count(x)` the values of x it has,
  // which are the rows where x is not NULL.
  if (name == "count")
    return cudf::make_count_aggregation<cudf::groupby_aggregation>(
        measureOp.getArguments().empty() ? cudf::null_policy::INCLUDE : cudf::null_policy::EXCLUDE);
  if (name == "sum")
    return cudf::make_sum_aggregation<cudf::groupby_aggregation>();
  if (name == "min")
    return cudf::make_min_aggregation<cudf::groupby_aggregation>();
  if (name == "max")
    return cudf::make_max_aggregation<cudf::groupby_aggregation>();
  // A mean, for the same reason an ungrouped average is one: cuDF sees
  // every row of a group at once, so there are no partials to fold.
  if (name == "avg")
    return cudf::make_mean_aggregation<cudf::groupby_aggregation>();
  return measureOp.emitError() << "cuDF has no grouped aggregation for the aggregate function '"
                               << name << "'";
}

/// Groups `table`, the rows that reached the aggregate, by the aggregate's
/// keys, and answers with a row per group: the keys first and the measures
/// after, in the order they are yielded, which is how the aggregate lays
/// out its result.
FailureOr<std::unique_ptr<cudf::table>> groupTable(AggregateOp aggregateOp,
                                                   SymbolTable &planSymbols,
                                                   const DictionaryMap &dictionaries,
                                                   cudf::table_view table) {
  if (table.num_columns() == 0)
    return aggregateOp.emitError() << "grouping a table with no columns";

  TreeBuilder keyBuilder(planSymbols, dictionaries);
  const auto keyExpressions = keyBuilder.build(aggregateOp.getKeys());
  if (failed(keyExpressions))
    return failure();
  std::vector<std::unique_ptr<cudf::column>> keyColumns;
  for (const ast::expression *expression : *keyExpressions)
    keyColumns.push_back(cudf::compute_column(table, *expression));
  cudf::table keys(std::move(keyColumns));

  auto measuresYield = cast<YieldOp>(aggregateOp.getMeasures().front().getTerminator());
  std::vector<std::unique_ptr<cudf::column>> arguments;
  std::vector<cudf::groupby::aggregation_request> requests;
  std::vector<cudf::data_type> resultTypes;
  for (Value yielded : measuresYield.getValues()) {
    auto measureOp = cast<MeasureOp>(yielded.getDefiningOp());
    if (measureOp.getInvocation() == AggregateInvocation::Distinct)
      return measureOp.emitError() << "cuDF is not asked for a distinct aggregate yet";

    const auto name = measureNameOf(measureOp, planSymbols);
    if (failed(name))
      return failure();
    auto aggregation = groupAggregationOf(measureOp, *name);
    if (failed(aggregation))
      return failure();
    const auto resultType = cudfType(measureOp, measureOp.getResult().getType());
    if (failed(resultType))
      return failure();
    auto argument = measureArgumentOf(aggregateOp, measureOp, planSymbols, dictionaries, table);
    if (failed(argument))
      return failure();

    // cuDF's grouped mean sums a floating-point column in its own type, and
    // two floats near the top of theirs sum to infinity. The quotient has
    // to be arrived at in a type wide enough to hold the sum.
    if (*name == "avg" && (*argument)->type().id() == cudf::type_id::FLOAT32)
      *argument = cudf::cast((*argument)->view(), cudf::data_type(cudf::type_id::FLOAT64));

    // `count()` is over no column, and cuDF still needs one with a row for
    // every row it groups. A key is always there, and a count that
    // includes NULLs counts its rows whatever they hold.
    cudf::groupby::aggregation_request request;
    request.values = *argument ? (*argument)->view() : keys.get_column(0).view();
    request.aggregations.push_back(std::move(*aggregation));
    requests.push_back(std::move(request));
    arguments.push_back(std::move(*argument));
    resultTypes.push_back(*resultType);
  }

  // NULL is a group like any other, where cuDF's default is to drop the
  // rows whose keys have one.
  cudf::groupby::groupby grouping(keys.view(), cudf::null_policy::INCLUDE);
  auto [groupKeys, results] = grouping.aggregate(requests);

  // cuDF answers each fold in a type of its own choosing: a count in its
  // size type, a sum in the widest of its kind, a mean in a double. Each is
  // put in the type the plan asked for, which is the last step a unit's
  // measure takes too.
  auto columns = groupKeys->release();
  for (auto [result, resultType] : llvm::zip_equal(results, resultTypes)) {
    auto column = std::move(result.results.front());
    if (column->type() != resultType)
      column = cudf::cast(column->view(), resultType);
    columns.push_back(std::move(column));
  }
  cudf::table grouped(std::move(columns));

  std::vector<cudf::size_type> keyIndices(keys.num_columns());
  std::iota(keyIndices.begin(), keyIndices.end(), 0);
  std::vector<cudf::order> columnOrder(keyIndices.size(), cudf::order::ASCENDING);
  std::vector<cudf::null_order> nullPrecedence(keyIndices.size(), cudf::null_order::AFTER);
  return cudf::sort_by_key(grouped.view(), grouped.view().select(keyIndices), columnOrder,
                           nullPrecedence);
}

/// Reduces `table`, the `rows` rows that reached the aggregate, to what it
/// answers with: the one row of an aggregate with no keys, a column per
/// measure in the order they are yielded, or a row per group of one that
/// has keys. The rows are counted apart from the table, since a table of
/// no columns, which is what COUNT(*) reads, has no column to count them
/// by.
FailureOr<std::unique_ptr<cudf::table>> reduceTable(AggregateOp aggregateOp,
                                                    SymbolTable &planSymbols,
                                                    const DictionaryMap &dictionaries,
                                                    cudf::table_view table, int64_t rows) {
  auto keysYield = cast<YieldOp>(aggregateOp.getKeys().front().getTerminator());
  if (!keysYield.getValues().empty())
    return groupTable(aggregateOp, planSymbols, dictionaries, table);

  auto measuresYield = cast<YieldOp>(aggregateOp.getMeasures().front().getTerminator());
  std::vector<std::unique_ptr<cudf::column>> reduced;
  for (Value yielded : measuresYield.getValues()) {
    auto measureOp = cast<MeasureOp>(yielded.getDefiningOp());
    const auto measureName = measureNameOf(measureOp, planSymbols);
    if (failed(measureName))
      return failure();

    // `count()` reduces nothing at all and only needs the row count.
    const auto argument =
        measureArgumentOf(aggregateOp, measureOp, planSymbols, dictionaries, table);
    if (failed(argument))
      return failure();
    cudf::column_view over = *argument ? (*argument)->view() : cudf::column_view();

    const auto resultType = cudfType(measureOp, measureOp.getResult().getType());
    if (failed(resultType))
      return failure();

    auto column = reduceColumn(measureOp, *measureName, over, *resultType, rows);
    if (failed(column))
      return failure();
    reduced.push_back(std::move(*column));
  }
  return std::make_unique<cudf::table>(std::move(reduced));
}

} // namespace

//===----------------------------------------------------------------------===//
// Running a plan
//===----------------------------------------------------------------------===//

FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
mlir::meld::runPlanWithCudf(ModuleOp module,
                            const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables,
                            const DictionaryMap &dictionaries) {
  Location loc = module.getLoc();
  std::vector<std::shared_ptr<arrow::Table>> outputs;

  for (PlanOp planOp : module.getOps<PlanOp>()) {
    SymbolTable planSymbols(planOp);

    for (RootOp rootOp : planOp.getBody().getOps<RootOp>()) {
      AggregateAnswer answer = aggregateAnswerOf(rootOp);

      auto ordering = orderingOf(rootOrderingOf(rootOp).stages);
      if (failed(ordering))
        return failure();

      // Before the query runs, so that a domain with no dictionary is
      // found now rather than after the work.
      auto decodedColumns = decodedColumnsOf(rootOp.getRelationType(), dictionaries);

      // cuDF orders the rows while they are still its own columns, which
      // is before the codes have become the strings they stand for, and
      // codes run in the order the strings were stored. The compiling
      // backends decode first and order the strings.
      for (const OrderingStage &stage : *ordering)
        for (const SortKey &key : stage.keys)
          for (const DecodedColumn &decoded : decodedColumns)
            if (decoded.column == key.column)
              return rootOp.emitError()
                     << "cuDF orders by column " << key.column
                     << " while it still holds codes, which are not in the order of the "
                        "strings they stand for";

      auto resultNames = llvm::to_vector(rootOp.getNames().getAsValueRange<StringAttr>());
      auto outputSchema = toArrowSchema(rootOp.getRelationType(), resultNames);
      if (!outputSchema.ok())
        return rootOp.emitError() << "the result has no Arrow schema: "
                                  << outputSchema.status().message();

      std::unique_ptr<cudf::table> current;
      // The rows an ordering gathered, which the answer is a view of and
      // so has to outlive it.
      std::unique_ptr<cudf::table> ordered;
      cudf::table_view answered;

      try {
        RelationRunner runner(rootOp, planSymbols, dictionaries, tables);
        auto rows = runner.run(answer.aggregateOp ? answer.aggregateOp.getInput()
                                                  : rootOrderingOf(rootOp).rows);
        if (failed(rows))
          return failure();
        current = std::move(rows->table);

        if (answer.aggregateOp) {
          auto reduced = reduceTable(answer.aggregateOp, planSymbols, dictionaries, current->view(),
                                     rows->count);
          if (failed(reduced))
            return failure();
          current = std::move(*reduced);
        }

        // A root may ask for the keys and measures in an order of its
        // own, which says where a column goes and nothing about what is
        // in one, so the answer is read off the columns as they stand.
        answered = answer.columns.empty() ? current->view()
                                          : current->view().select(std::vector<cudf::size_type>(
                                                answer.columns.begin(), answer.columns.end()));

        // Last of all, over the answer's own columns: a sort key is a
        // field of what the root answers with, and the rows to put in
        // order are all of them.
        answered = windowOfOrdered(answered, *ordering, ordered);
      } catch (const std::exception &error) {
        return emitError(loc) << "cuDF could not run the plan: " << error.what();
      }

      auto result = toArrow(answered, *outputSchema);
      if (!result.ok())
        return emitError(loc) << result.status().message();

      if (!decodedColumns.empty()) {
        result = decodeAnswer(**result, decodedColumns);
        if (!result.ok())
          return emitError(loc) << result.status().message();
      }

      outputs.push_back(*result);
    }
  }

  return outputs;
}

#endif // MELD_ENABLE_CUDF
