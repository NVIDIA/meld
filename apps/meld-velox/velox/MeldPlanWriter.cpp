/*
 * Part of Meld, under the Apache License v2.0.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "MeldPlanWriter.h"

#include "velox/core/Expressions.h"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <cstring>
#include <map>
#include <unordered_map>

namespace facebook::presto::meld {

using namespace facebook::velox;

namespace {

/// Why a plan cannot be written. Thrown from wherever that is found, and
/// caught once, at the top, as the reason the caller is given.
struct Refusal {
  std::string reason;
};

template <typename... Args>
[[noreturn]] void refuse(fmt::format_string<Args...> format, Args &&...args) {
  throw Refusal{fmt::format(format, std::forward<Args>(args)...)};
}

constexpr const char *kComparisonUrn =
    "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml";
constexpr const char *kBooleanUrn =
    "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml";
constexpr const char *kArithmeticUrn =
    "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml";
constexpr const char *kAggregateUrn = "https://github.com/substrait-io/substrait/blob/main/"
                                      "extensions/functions_aggregate_generic.yaml";

/// A scalar type as Meld writes it, and as a Substrait function key spells
/// it. Velox has no type that promises no NULLs, so whether a value may be
/// NULL is carried beside its type rather than in it.
struct ScalarType {
  std::string meld;
  std::string key;
};

ScalarType scalarTypeOf(const TypePtr &type) {
  if (type->isDate()) {
    return {"!meld.date", "date"};
  }
  switch (type->kind()) {
  case TypeKind::BOOLEAN:
    return {"i1", "bool"};
  case TypeKind::TINYINT:
    return {"i8", "i8"};
  case TypeKind::SMALLINT:
    return {"i16", "i16"};
  case TypeKind::INTEGER:
    return {"i32", "i32"};
  case TypeKind::BIGINT:
    if (type->isDecimal()) {
      break;
    }
    return {"i64", "i64"};
  case TypeKind::REAL:
    return {"f32", "fp32"};
  case TypeKind::DOUBLE:
    return {"f64", "fp64"};
  default:
    break;
  }
  refuse("Meld has no type for {}", type->toString());
}

struct Value {
  std::string name;
  TypePtr type;
  bool nullable;

  std::string meldType() const {
    auto scalar = scalarTypeOf(type).meld;
    return nullable ? "!meld.nullable<" + scalar + ">" : scalar;
  }
};

std::string relationType(const std::vector<Value> &fields) {
  std::string text = "!meld.relation<";
  for (size_t i = 0; i < fields.size(); ++i) {
    text += (i ? ", " : "") + fields[i].meldType();
  }
  return text + ">";
}

std::string joined(const std::vector<Value> &values, std::string (*part)(const Value &)) {
  std::string text;
  for (size_t i = 0; i < values.size(); ++i) {
    text += (i ? ", " : "") + part(values[i]);
  }
  return text;
}

std::string nameOf(const Value &value) { return value.name; }

std::string typeOf(const Value &value) { return value.meldType(); }

/// A function Meld is asked to compute, as Velox names it and as Substrait
/// does.
struct Function {
  const char *urn;
  const char *name;
  enum class Kind { kComparison, kBetween, kLogical, kNot, kArithmetic } kind;
};

const std::unordered_map<std::string, Function> &scalarFunctions() {
  static const std::unordered_map<std::string, Function> functions = {
      {"eq", {kComparisonUrn, "equal", Function::Kind::kComparison}},
      {"neq", {kComparisonUrn, "not_equal", Function::Kind::kComparison}},
      {"lt", {kComparisonUrn, "lt", Function::Kind::kComparison}},
      {"lte", {kComparisonUrn, "lte", Function::Kind::kComparison}},
      {"gt", {kComparisonUrn, "gt", Function::Kind::kComparison}},
      {"gte", {kComparisonUrn, "gte", Function::Kind::kComparison}},
      {"between", {kComparisonUrn, "between", Function::Kind::kBetween}},
      {"and", {kBooleanUrn, "and", Function::Kind::kLogical}},
      {"or", {kBooleanUrn, "or", Function::Kind::kLogical}},
      {"not", {kBooleanUrn, "not", Function::Kind::kNot}},
      {"plus", {kArithmeticUrn, "add", Function::Kind::kArithmetic}},
      {"minus", {kArithmeticUrn, "subtract", Function::Kind::kArithmetic}},
      {"multiply", {kArithmeticUrn, "multiply", Function::Kind::kArithmetic}},
      {"divide", {kArithmeticUrn, "divide", Function::Kind::kArithmetic}},
  };
  return functions;
}

class PlanWriter {
public:
  explicit PlanWriter(std::string functionPrefix) : functionPrefix_(std::move(functionPrefix)) {}

  std::string write(const RowTypePtr &inputType, const std::vector<core::PlanNodePtr> &nodes) {
    std::vector<Value> fields;
    std::vector<std::string> columns;
    for (size_t i = 0; i < inputType->size(); ++i) {
      fields.push_back({"", inputType->childAt(i), true});
      columns.push_back(fmt::format("\"i{}\"", i));
    }
    names_ = inputType->names();

    std::string relation = "%input";
    body_ += fmt::format("    {} = meld.named_table [\"velox\", \"input\"] columns [{}]\n"
                         "        : {}\n",
                         relation, fmt::join(columns, ", "), relationType(fields));

    for (const auto &node : nodes) {
      if (auto filter = std::dynamic_pointer_cast<const core::FilterNode>(node)) {
        relation = writeFilter(*filter, relation, fields);
      } else if (auto project = std::dynamic_pointer_cast<const core::ProjectNode>(node)) {
        relation = writeProject(*project, relation, fields);
      } else if (auto aggregation = std::dynamic_pointer_cast<const core::AggregationNode>(node)) {
        relation = writeAggregation(*aggregation, relation, fields);
      } else {
        refuse("Meld does not run a {} node", node->name());
      }
    }

    std::vector<std::string> rootNames;
    for (size_t i = 0; i < fields.size(); ++i) {
      rootNames.push_back(fmt::format("\"o{}\"", i));
    }

    std::string text = "meld.plan version \"0.99.0\" {\n";
    for (const auto &[urn, symbol] : urns_) {
      text += fmt::format("  meld.extension_urn @{} \"{}\"\n", symbol, urn);
    }
    for (const auto &declaration : declarations_) {
      text += declaration;
    }
    text += fmt::format("\n  meld.root names [{}] {{\n", fmt::join(rootNames, ", "));
    text += body_;
    text += fmt::format("    meld.yield {} : {}\n  }}\n}}\n", relation, relationType(fields));
    return text;
  }

private:
  /// The block arguments of a region over `fields`, which the expressions
  /// inside refer to by the names Velox gave the fields.
  std::string openRegion(const std::vector<Value> &fields) {
    scope_.clear();
    std::vector<Value> arguments;
    for (size_t i = 0; i < fields.size(); ++i) {
      Value argument = fields[i];
      argument.name = fmt::format("%a{}", i);
      scope_[names_[i]] = argument;
      arguments.push_back(argument);
    }
    return fmt::format("    ^bb0({}):\n", joined(arguments, [](const Value &value) {
                         return value.name + ": " + value.meldType();
                       }));
  }

  std::string fresh() { return fmt::format("%v{}", nextValue_++); }

  std::string relationName() { return fmt::format("%r{}", nextRelation_++); }

  std::string declare(const char *urn, const std::string &key) {
    auto found = functions_.find(key);
    if (found != functions_.end()) {
      return found->second;
    }
    auto [entry, added] = urns_.emplace(urn, fmt::format("u{}", urns_.size()));
    auto symbol = fmt::format("@f{}", functions_.size());
    functions_[key] = symbol;
    declarations_.push_back(
        fmt::format("  meld.function {} in @{} \"{}\"\n", symbol, entry->second, key));
    return symbol;
  }

  std::string keyOf(const std::string &name, const std::vector<Value> &args) {
    std::string key = name + ":";
    for (size_t i = 0; i < args.size(); ++i) {
      key += (i ? "_" : "") + scalarTypeOf(args[i].type).key;
    }
    return key;
  }

  std::string unprefixed(const std::string &name) const {
    if (name.compare(0, functionPrefix_.size(), functionPrefix_) == 0) {
      return name.substr(functionPrefix_.size());
    }
    return name;
  }

  Value emit(const core::TypedExprPtr &expr, std::string &region) {
    switch (expr->kind()) {
    case core::ExprKind::kFieldAccess:
      return emitField(*std::static_pointer_cast<const core::FieldAccessTypedExpr>(expr));
    case core::ExprKind::kConstant:
      return emitConstant(*std::static_pointer_cast<const core::ConstantTypedExpr>(expr), region);
    case core::ExprKind::kCall:
      return emitCall(*std::static_pointer_cast<const core::CallTypedExpr>(expr), region);
    case core::ExprKind::kCast:
      return emitCast(*std::static_pointer_cast<const core::CastTypedExpr>(expr), region);
    default:
      refuse("Meld does not compute {}", expr->toString());
    }
  }

  Value emitField(const core::FieldAccessTypedExpr &field) {
    if (!field.isInputColumn()) {
      refuse("Meld does not reach into {}", field.toString());
    }
    auto found = scope_.find(field.name());
    if (found == scope_.end()) {
      refuse("no column {} to read", field.name());
    }
    return found->second;
  }

  Value emitConstant(const core::ConstantTypedExpr &constant, std::string &region) {
    const auto &type = constant.type();
    auto scalar = scalarTypeOf(type);
    Value value{fresh(), type, false};
    if (constant.isNull()) {
      value.nullable = true;
      region += fmt::format("      {} = meld.null : {}\n", value.name, value.meldType());
      return value;
    }

    Variant literal =
        constant.hasValueVector() ? constant.valueVector()->variantAt(0) : constant.value();

    std::string spelled;
    if (type->isDate()) {
      spelled =
          fmt::format("#meld.date<\"{}\">", DATE()->toString(literal.value<TypeKind::INTEGER>()));
    } else {
      switch (type->kind()) {
      case TypeKind::BOOLEAN:
        spelled = literal.value<TypeKind::BOOLEAN>() ? "true" : "false";
        break;
      case TypeKind::TINYINT:
        spelled = fmt::format("{} : i8", static_cast<int>(literal.value<TypeKind::TINYINT>()));
        break;
      case TypeKind::SMALLINT:
        spelled = fmt::format("{} : i16", literal.value<TypeKind::SMALLINT>());
        break;
      case TypeKind::INTEGER:
        spelled = fmt::format("{} : i32", literal.value<TypeKind::INTEGER>());
        break;
      case TypeKind::BIGINT:
        spelled = fmt::format("{} : i64", literal.value<TypeKind::BIGINT>());
        break;
      case TypeKind::REAL: {
        // As the bits, so that the value Meld reads is the value Velox
        // holds and not the nearest one to a decimal rendering of it.
        float number = literal.value<TypeKind::REAL>();
        uint32_t bits;
        std::memcpy(&bits, &number, sizeof bits);
        spelled = fmt::format("0x{:08X} : f32", bits);
        break;
      }
      case TypeKind::DOUBLE: {
        double number = literal.value<TypeKind::DOUBLE>();
        uint64_t bits;
        std::memcpy(&bits, &number, sizeof bits);
        spelled = fmt::format("0x{:016X} : f64", bits);
        break;
      }
      default:
        refuse("Meld has no literal of type {}", type->toString());
      }
    }
    region += fmt::format("      {} = meld.literal {}\n", value.name, spelled);
    return value;
  }

  Value emitCall(const core::CallTypedExpr &call, std::string &region) {
    auto name = unprefixed(call.name());
    auto found = scalarFunctions().find(name);
    if (found == scalarFunctions().end()) {
      refuse("Meld does not compute the function {}", call.name());
    }
    const Function &function = found->second;

    std::vector<Value> args;
    for (const auto &input : call.inputs()) {
      args.push_back(emit(input, region));
    }

    // Substrait's AND and OR take two arguments in Meld's lowering; Velox's
    // take any number, which is the same as nesting them.
    if (function.kind == Function::Kind::kLogical && args.size() > 2) {
      Value running = args[0];
      for (size_t i = 1; i < args.size(); ++i) {
        running = emitApplication(function, name, {running, args[i]}, call.type(), region);
      }
      return running;
    }
    return emitApplication(function, name, args, call.type(), region);
  }

  Value emitApplication(const Function &function, const std::string &name,
                        const std::vector<Value> &args, const TypePtr &resultType,
                        std::string &region) {
    // Substrait's AND and OR are declared variadic over one type, and the
    // key names that type once.
    std::string key =
        function.kind == Function::Kind::kLogical || function.kind == Function::Kind::kNot
            ? std::string(function.name) + ":bool"
            : keyOf(function.name, args);
    auto symbol = declare(function.urn, key);

    bool nullable = false;
    for (const auto &arg : args) {
      nullable |= arg.nullable;
    }
    Value result{fresh(), resultType, nullable};
    region += fmt::format("      {} = meld.call {}({}) : ({}) -> {}\n", result.name, symbol,
                          joined(args, nameOf), joined(args, typeOf), result.meldType());
    return result;
  }

  Value emitCast(const core::CastTypedExpr &cast, std::string &region) {
    VELOX_CHECK_EQ(cast.inputs().size(), 1);
    Value input = emit(cast.inputs()[0], region);
    if (scalarTypeOf(input.type).meld == scalarTypeOf(cast.type()).meld) {
      return Value{input.name, cast.type(), input.nullable};
    }
    Value result{fresh(), cast.type(), input.nullable || cast.isTryCast()};
    region += fmt::format("      {} = meld.cast {} : {} to {} failure {}\n", result.name,
                          input.name, input.meldType(), result.meldType(),
                          cast.isTryCast() ? "return_null" : "error");
    return result;
  }

  std::string writeFilter(const core::FilterNode &filter, const std::string &input,
                          std::vector<Value> &fields) {
    std::string region = openRegion(fields);
    Value condition = emit(filter.filter(), region);
    if (condition.type->kind() != TypeKind::BOOLEAN) {
      refuse("a filter on {}", condition.type->toString());
    }
    auto relation = relationName();
    body_ += fmt::format("\n    {} = meld.filter {} {{\n{}      meld.yield {} : {}\n    }}\n",
                         relation, input, region, condition.name, condition.meldType());
    return relation;
  }

  std::string writeProject(const core::ProjectNode &project, const std::string &input,
                           std::vector<Value> &fields) {
    std::string region = openRegion(fields);
    std::vector<Value> outputs;
    for (const auto &projection : project.projections()) {
      outputs.push_back(emit(projection, region));
    }
    auto relation = relationName();
    body_ += fmt::format("\n    {} = meld.project {} {{\n{}      meld.yield {} : {}\n    }} : {}\n",
                         relation, input, region, joined(outputs, nameOf), joined(outputs, typeOf),
                         relationType(outputs));
    fields = std::move(outputs);
    names_ = project.names();
    return relation;
  }

  std::string writeAggregation(const core::AggregationNode &aggregation, const std::string &input,
                               std::vector<Value> &fields) {
    if (aggregation.step() != core::AggregationNode::Step::kPartial) {
      refuse("Meld runs partial aggregations only, not {}",
             core::AggregationNode::toName(aggregation.step()));
    }
    if (!aggregation.globalGroupingSets().empty() || aggregation.groupId().has_value()) {
      refuse("Meld runs one grouping set");
    }

    std::string keyRegion = openRegion(fields);
    std::vector<Value> keys;
    for (const auto &key : aggregation.groupingKeys()) {
      keys.push_back(emitField(*key));
    }

    std::string measureRegion = openRegion(fields);
    const auto &outputType = aggregation.outputType();
    std::vector<Value> measures;
    for (size_t i = 0; i < aggregation.aggregates().size(); ++i) {
      measures.push_back(emitMeasure(aggregation.aggregates()[i],
                                     outputType->childAt(keys.size() + i), measureRegion));
    }

    auto relation = relationName();
    std::vector<Value> outputs = keys;
    outputs.insert(outputs.end(), measures.begin(), measures.end());
    body_ += fmt::format(
        "\n    {} = meld.aggregate {} keys {{\n{}      meld.yield{}\n"
        "    }} measures {{\n{}      meld.yield {} : {}\n    }} : {}\n",
        relation, input, keyRegion,
        keys.empty() ? std::string() : " " + joined(keys, nameOf) + " : " + joined(keys, typeOf),
        measureRegion, joined(measures, nameOf), joined(measures, typeOf), relationType(outputs));
    fields = std::move(outputs);
    names_ = outputType->names();
    return relation;
  }

  /// One aggregate, answering at the type Velox's partial aggregation
  /// answers it at. Whether Meld answers at that type too is Meld's to say
  /// when the plan is checked.
  Value emitMeasure(const core::AggregationNode::Aggregate &aggregate, const TypePtr &resultType,
                    std::string &region) {
    if (aggregate.mask) {
      refuse("Meld runs no aggregate with a mask");
    }
    if (aggregate.distinct) {
      refuse("Meld runs no distinct aggregate");
    }
    if (!aggregate.sortingKeys.empty()) {
      refuse("Meld runs no ordered aggregate");
    }

    auto name = unprefixed(aggregate.call->name());
    if (name != "sum" && name != "count" && name != "min" && name != "max") {
      refuse("Meld does not compute the aggregate {}", aggregate.call->name());
    }

    std::vector<Value> args;
    for (const auto &input : aggregate.call->inputs()) {
      auto field = std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(input);
      if (!field) {
        refuse("an aggregate over {}", input->toString());
      }
      args.push_back(emitField(*field));
    }

    auto symbol = declare(name == "count" ? kAggregateUrn : kArithmeticUrn, keyOf(name, args));
    Value result{fresh(), resultType, name != "count"};
    region += fmt::format("      {} = meld.measure all {}({}) : ({}) -> {}\n", result.name, symbol,
                          joined(args, nameOf), joined(args, typeOf), result.meldType());
    return result;
  }

  const std::string functionPrefix_;
  std::map<std::string, std::string> urns_;
  std::map<std::string, std::string> functions_;
  std::vector<std::string> declarations_;
  std::string body_;
  std::vector<std::string> names_;
  std::unordered_map<std::string, Value> scope_;
  int nextValue_{0};
  int nextRelation_{0};
};

} // namespace

std::optional<MeldPlan> writeMeldPlan(const RowTypePtr &inputType,
                                      const std::vector<core::PlanNodePtr> &nodes,
                                      const std::string &functionPrefix, std::string &reason) {
  VELOX_CHECK(!nodes.empty());
  try {
    PlanWriter writer(functionPrefix);
    MeldPlan plan;
    plan.text = writer.write(inputType, nodes);
    plan.inputType = inputType;
    plan.outputType = nodes.back()->outputType();
    return plan;
  } catch (const Refusal &refusal) {
    reason = refusal.reason;
    return std::nullopt;
  }
}

} // namespace facebook::presto::meld
