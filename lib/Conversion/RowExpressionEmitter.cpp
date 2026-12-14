//===- RowExpressionEmitter.cpp - Expressions over one row ------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "RowExpressionEmitter.h"

#include "meld/Support/Fatal.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <limits>

using namespace mlir;
using namespace mlir::meld;

//===----------------------------------------------------------------------===//
// NULLs
//===----------------------------------------------------------------------===//

Value RowExpressionEmitter::isAnyNull(ArrayRef<FieldValue> arguments) {
  Value result;
  for (const FieldValue &argument : arguments) {
    if (!argument.nullable())
      continue;
    result = result ? builder_.create<arith::OrIOp>(loc_, result, argument.isNull).getResult()
                    : argument.isNull;
  }
  return result;
}

Value RowExpressionEmitter::trueAndNotNull(FieldValue value) {
  if (!value.nullable())
    return value.payload;
  return builder_.create<arith::AndIOp>(loc_, value.payload, context_.negate(value.isNull));
}

FieldValue RowExpressionEmitter::withStrictNullFlag(const Call &call, Value value) {
  if (!call.resultNullable)
    return FieldValue{value, Value()};
  Value isNull = isAnyNull(call.arguments);
  return FieldValue{value, isNull ? isNull : context_.constantFalse()};
}

//===----------------------------------------------------------------------===//
// Calls
//===----------------------------------------------------------------------===//

InFlightDiagnostic RowExpressionEmitter::wrongArity(const Call &call, unsigned expected) {
  return call.emitError() << "'" << call.name << "' takes " << expected << " arguments, got "
                          << call.operands.size();
}

Value RowExpressionEmitter::compareOperands(const Call &call, arith::CmpIPredicate intPredicate,
                                            arith::CmpFPredicate floatPredicate) {
  if (call.isFloat)
    return builder_.create<arith::CmpFOp>(loc_, floatPredicate, call.operands[0], call.operands[1]);
  return builder_.create<arith::CmpIOp>(loc_, intPredicate, call.operands[0], call.operands[1]);
}

FailureOr<FieldValue> RowExpressionEmitter::emitArithmetic(const Call &call) {
  if (call.operands.size() != 2)
    return wrongArity(call, 2);

  Value lhs = call.operands[0], rhs = call.operands[1];
  auto integer = dyn_cast<IntegerType>(valueTypeOf(CallOp(call.op).getResult().getType()));
  if (integer && call.name != "divide") {
    auto checked = builder_.create<func::CallOp>(loc_, checkedIntegerFunc(call.name, integer),
                                                 ValueRange{lhs, rhs});
    reportOverflow(checked.getResult(1), call.arguments);
    return withStrictNullFlag(call, checked.getResult(0));
  }

  Value result;
  if (call.name == "add")
    result = call.isFloat ? builder_.create<arith::AddFOp>(loc_, lhs, rhs).getResult()
                          : builder_.create<arith::AddIOp>(loc_, lhs, rhs).getResult();
  else if (call.name == "subtract")
    result = call.isFloat ? builder_.create<arith::SubFOp>(loc_, lhs, rhs).getResult()
                          : builder_.create<arith::SubIOp>(loc_, lhs, rhs).getResult();
  else if (call.name == "multiply")
    result = call.isFloat ? builder_.create<arith::MulFOp>(loc_, lhs, rhs).getResult()
                          : builder_.create<arith::MulIOp>(loc_, lhs, rhs).getResult();
  else
    result = call.isFloat ? builder_.create<arith::DivFOp>(loc_, lhs, rhs).getResult()
                          : builder_.create<arith::DivSIOp>(loc_, lhs, rhs).getResult();

  if (call.checkedDigits) {
    Call checked = call;
    if (call.name == "multiply") {
      checkFits(checked, "meld_int128_product_fits", lhs, rhs);
    } else {
      // A subtrahend of no more than 38 digits negates without wrapping.
      Value addend = call.name == "add"
                         ? rhs
                         : builder_.create<arith::SubIOp>(loc_, context_.zeroOf(rhs.getType()), rhs)
                               .getResult();
      checkFits(checked, "meld_int128_sum_fits", lhs, addend);
    }
    reportOverflow(checked.overflowed, call.arguments);
  }
  return withStrictNullFlag(call, result);
}

FailureOr<FieldValue> RowExpressionEmitter::emitNullTest(const Call &call) {
  if (call.operands.size() != 1)
    return wrongArity(call, 1);
  // Never NULL, of an argument of any type: only its NULL flag is read.
  Value isNull = call.arguments[0].nullable() ? call.arguments[0].isNull : context_.constantFalse();
  Value result = call.name == "is_null" ? isNull : context_.negate(isNull);
  return FieldValue{result, call.resultNullable ? context_.constantFalse() : Value()};
}

FailureOr<FieldValue> RowExpressionEmitter::emitComparison(const Call &call) {
  if (call.operands.size() != 2)
    return wrongArity(call, 2);

  if (call.name == "equal")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::eq, arith::CmpFPredicate::OEQ));
  if (call.name == "is_not_distinct_from") {
    // Never NULL: two NULLs are not distinct, and a NULL is from a value.
    Value lhsNull =
        call.arguments[0].nullable() ? call.arguments[0].isNull : context_.constantFalse();
    Value rhsNull =
        call.arguments[1].nullable() ? call.arguments[1].isNull : context_.constantFalse();
    Value same = compareOperands(call, arith::CmpIPredicate::eq, arith::CmpFPredicate::OEQ);
    Value sameNullness =
        builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq, lhsNull, rhsNull);
    Value result = builder_.create<arith::AndIOp>(
        loc_, sameNullness, builder_.create<arith::OrIOp>(loc_, lhsNull, same));
    return FieldValue{result, call.resultNullable ? context_.constantFalse() : Value()};
  }
  if (call.name == "not_equal")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::ne, arith::CmpFPredicate::ONE));
  if (call.name == "lt")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::slt, arith::CmpFPredicate::OLT));
  if (call.name == "lte")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::sle, arith::CmpFPredicate::OLE));
  if (call.name == "gt")
    return withStrictNullFlag(
        call, compareOperands(call, arith::CmpIPredicate::sgt, arith::CmpFPredicate::OGT));
  return withStrictNullFlag(
      call, compareOperands(call, arith::CmpIPredicate::sge, arith::CmpFPredicate::OGE));
}

// Substrait's `between` is inclusive at both ends and strict in all three
// arguments, so it is a pair of comparisons rather than an `and`.
FailureOr<FieldValue> RowExpressionEmitter::emitBetween(const Call &call) {
  if (call.operands.size() != 3)
    return wrongArity(call, 3);

  Value value = call.operands[0], low = call.operands[1], high = call.operands[2];
  Value atLeast, atMost;
  if (call.isFloat) {
    atLeast = builder_.create<arith::CmpFOp>(loc_, arith::CmpFPredicate::OGE, value, low);
    atMost = builder_.create<arith::CmpFOp>(loc_, arith::CmpFPredicate::OLE, value, high);
  } else {
    atLeast = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sge, value, low);
    atMost = builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sle, value, high);
  }
  return withStrictNullFlag(call, builder_.create<arith::AndIOp>(loc_, atLeast, atMost));
}

FailureOr<FieldValue> RowExpressionEmitter::emitNot(const Call &call) {
  if (call.operands.size() != 1)
    return wrongArity(call, 1);
  return withStrictNullFlag(call, context_.negate(call.operands[0]));
}

// `and` and `or` are the two that are not strict. A false beside a NULL
// settles an `and`, and a true settles an `or`, so the NULL cannot change the
// answer and does not reach it. An argument is computed only where those
// before it leave the answer unsettled, as DuckDB computes one: where it is
// not needed, it must not report an overflow.
FailureOr<FieldValue> RowExpressionEmitter::emitAndOr(CallOp callOp, bool isAnd) {
  OperandRange operands = callOp.getArguments();
  if (operands.empty())
    return callOp.emitError() << "'" << (isAnd ? "and" : "or")
                              << "' takes at least one argument, got none";

  // The value that settles the answer on its own, known for certain.
  auto settles = [&](const FieldValue &argument) -> Value {
    Value known = isAnd ? context_.negate(argument.payload) : argument.payload;
    if (!argument.nullable())
      return known;
    return builder_.create<arith::AndIOp>(loc_, known, context_.negate(argument.isNull));
  };

  auto first = lookupOrEmit(operands.front());
  if (failed(first))
    return failure();
  FieldValue result = *first;
  for (Value operand : operands.drop_front()) {
    auto computed = lookupOrEmitUnless(operand, settles(result));
    if (failed(computed))
      return failure();
    FieldValue next = *computed;
    if (!result.nullable() && !next.nullable()) {
      Value both =
          isAnd ? builder_.create<arith::AndIOp>(loc_, result.payload, next.payload).getResult()
                : builder_.create<arith::OrIOp>(loc_, result.payload, next.payload).getResult();
      result = FieldValue{both, Value()};
      continue;
    }

    Value settled = builder_.create<arith::OrIOp>(loc_, settles(result), settles(next));
    Value isNull =
        builder_.create<arith::AndIOp>(loc_, isAnyNull({result, next}), context_.negate(settled));
    // Settled decides the answer: false for `and`, true for `or`. Where
    // nothing settles it and nothing is NULL, both arguments are known.
    Value payload =
        isAnd ? builder_
                    .create<arith::AndIOp>(
                        loc_, builder_.create<arith::AndIOp>(loc_, result.payload, next.payload),
                        context_.negate(settled))
                    .getResult()
              : builder_
                    .create<arith::OrIOp>(
                        loc_, builder_.create<arith::OrIOp>(loc_, result.payload, next.payload),
                        settled)
                    .getResult();
    result = FieldValue{payload, isNull};
  }

  if (!isa<NullableType>(callOp.getResult().getType()))
    return FieldValue{result.payload, Value()};
  return FieldValue{result.payload, result.nullable() ? result.isNull : context_.constantFalse()};
}

// An argument already computed costs nothing to read, so only one that is
// not yet is put behind a branch. Where `skip` holds, what the branch
// answers is a false that is not NULL, which the answer, settled already,
// does not depend on.
FailureOr<FieldValue> RowExpressionEmitter::lookupOrEmitUnless(Value value, Value skip) {
  if (auto bound = bindings_.find(value); bound != bindings_.end())
    return bound->second;

  bool nullable = isa<NullableType>(value.getType());
  SmallVector<Type> types{context_.payloadType(value.getType())};
  if (nullable)
    types.push_back(builder_.getI1Type());
  auto ifOp = builder_.create<scf::IfOp>(loc_, types, context_.negate(skip),
                                         /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(builder_);
    builder_.setInsertionPointToStart(ifOp.thenBlock());
    // What is computed here is not there to be read past the branch.
    Scope scope(*this);
    auto computed = lookupOrEmit(value);
    if (failed(computed))
      return failure();
    SmallVector<Value> packed{computed->payload};
    if (nullable)
      packed.push_back(computed->nullable() ? computed->isNull : context_.constantFalse());
    builder_.create<scf::YieldOp>(loc_, packed);

    builder_.setInsertionPointToStart(ifOp.elseBlock());
    SmallVector<Value> skipped{context_.zeroOf(types.front())};
    if (nullable)
      skipped.push_back(context_.constantFalse());
    builder_.create<scf::YieldOp>(loc_, skipped);
  }
  return FieldValue{ifOp.getResult(0), nullable ? ifOp.getResult(1) : Value()};
}

/// Whether `callOp`, computing `name`, asks of a dictionary code only what
/// a code can answer: equality within one domain. Codes run in the order
/// the strings were stored, so an order or an arithmetic over them would
/// have to decode first.
///
/// A string constant is a code of the domain it is compared against, so it
/// counts as one of that domain's own.
static LogicalResult checkDictStringCall(CallOp callOp, StringRef name) {
  auto argumentTypes = llvm::map_to_vector(
      callOp.getArguments(), [](Value argument) { return valueTypeOf(argument.getType()); });
  Type resultType = valueTypeOf(callOp.getResult().getType());

  if (llvm::none_of(argumentTypes, llvm::IsaPred<DictStringType, StringType>) &&
      !isa<DictStringType, StringType>(resultType))
    return success();

  // One domain among them, and a string is of whichever it is.
  auto codes = llvm::make_filter_range(argumentTypes, llvm::IsaPred<DictStringType>);
  bool oneDomain = !codes.empty() && llvm::all_equal(codes);

  if ((name == "equal" || name == "not_equal" || name == "is_not_distinct_from") && oneDomain &&
      llvm::all_of(argumentTypes, llvm::IsaPred<DictStringType, StringType>) &&
      !isa<DictStringType, StringType>(resultType))
    return success();

  return callOp.emitError() << "no lowering for '" << name
                            << "' over dictionary codes: only equality within one domain";
}

//===----------------------------------------------------------------------===//
// Decimals
//===----------------------------------------------------------------------===//

static DecimalType decimalOf(Type type) { return dyn_cast<DecimalType>(valueTypeOf(type)); }

Value RowExpressionEmitter::rescale(Value value, unsigned fromScale, unsigned toScale,
                                    unsigned width) {
  auto type = builder_.getIntegerType(width);
  if (value.getType() != type)
    value = builder_.create<arith::ExtSIOp>(loc_, type, value);
  if (toScale == fromScale)
    return value;
  APInt factor(width, 1);
  for (unsigned digit = fromScale; digit < toScale; ++digit)
    factor *= 10;
  return builder_.create<arith::MulIOp>(loc_, value,
                                        context_.constantOf(builder_.getIntegerAttr(type, factor)));
}

// A result typed wide enough for every value its operands can hold, as
// Substrait and DuckDB type one, cannot overflow and is not checked. One
// narrower, as DuckDB caps a result at 38 digits, is: its operands where
// they are rescaled, and then what it comes to.
LogicalResult RowExpressionEmitter::alignDecimalOperands(Call &call) {
  auto types = llvm::map_to_vector(call.op.getArguments(),
                                   [](Value argument) { return decimalOf(argument.getType()); });
  if (llvm::none_of(types, [](DecimalType type) { return bool(type); }))
    return success();
  if (!llvm::all_of(types, [](DecimalType type) { return bool(type); }))
    return call.emitError() << "'" << call.name
                            << "' of a decimal and something else: the plan casts one of them";

  StringRef name = call.name;
  SmallVector<unsigned> scales;
  unsigned width;
  if (name == "add" || name == "subtract" || name == "multiply") {
    DecimalType result = decimalOf(call.op.getResult().getType());
    if (!result)
      return call.emitError() << "'" << name << "' of decimals answering other than a decimal";
    width = result.getStorageWidth();
    for (DecimalType type : types)
      if (type.getStorageWidth() > width)
        return call.emitError() << "'" << name << "' of " << type << " into the narrower "
                                << result;

    std::optional<unsigned> exact = DecimalType::exactPrecisionOf(name, types);
    if (!exact)
      return call.emitError() << "no bound on the digits '" << name << "' of decimals comes to";
    if (*exact > result.getPrecision())
      call.checkedDigits = result.getPrecision();

    // A product's scale is the sum of its operands', so it is the first
    // operand that is rescaled to leave the product at the result's.
    unsigned scale = result.getScale();
    if (name == "multiply") {
      if (types.size() != 2)
        return wrongArity(call, 2);
      unsigned productScale = types[0].getScale() + types[1].getScale();
      if (productScale > scale)
        return call.emitError() << "'multiply' of decimals to a scale of " << scale
                                << " drops digits of the product's scale of " << productScale;
      scales = {scale - types[1].getScale(), types[1].getScale()};
    } else {
      for (DecimalType type : types) {
        if (type.getScale() > scale)
          return call.emitError() << "'" << name << "' of a decimal of scale " << type.getScale()
                                  << " to a scale of " << scale << " drops digits";
        scales.push_back(scale);
      }
    }
  } else if (name == "equal" || name == "not_equal" || name == "is_not_distinct_from" ||
             name == "lt" || name == "lte" || name == "gt" || name == "gte" || name == "between") {
    // Compared at the finest of their scales, in as many bits as the
    // widest of their whole parts takes at that scale.
    unsigned scale = 0, whole = 0;
    for (DecimalType type : types) {
      scale = std::max(scale, type.getScale());
      whole = std::max(whole, type.getPrecision() - type.getScale());
    }
    if (whole + scale > DecimalType::maxPrecision)
      return call.emitError() << "'" << name << "' of decimals needs " << whole + scale
                              << " digits to compare them, more than 128 bits hold";
    width = DecimalType::storageWidthFor(whole + scale);
    scales.assign(types.size(), scale);
  } else {
    return call.emitError() << "no lowering for '" << name << "' over decimals";
  }

  for (auto [operand, type, scale] : llvm::zip_equal(call.operands, types, scales)) {
    if (call.checkedDigits && scale != type.getScale()) {
      APInt factor(128, 1);
      for (unsigned digit = type.getScale(); digit < scale; ++digit)
        factor *= 10;
      checkFits(call, "meld_int128_product_fits", operand,
                context_.constantOf(builder_.getIntegerAttr(builder_.getIntegerType(128), factor)));
    }
    operand = rescale(operand, type.getScale(), scale, width);
  }
  for (auto [argument, operand] : llvm::zip_equal(call.arguments, call.operands))
    argument.payload = operand;
  return success();
}

// A cast that rounds digits away is refused. A cast to fewer whole digits
// than its input may have is lowered only where it fails with an error:
// each row is checked, and a value that does not fit is reported as an
// overflow. Where it would answer NULL instead, it is refused.
FailureOr<Value> RowExpressionEmitter::castDecimal(CastOp castOp, FieldValue input) {
  DecimalType from = decimalOf(castOp.getInput().getType());
  DecimalType to = decimalOf(castOp.getResult().getType());
  Type toPayload = context_.payloadType(castOp.getResult().getType());
  Value payload = input.payload;
  auto refuse = [&]() {
    return castOp.emitError() << "no lowering for a cast from " << castOp.getInput().getType()
                              << " to " << castOp.getResult().getType();
  };

  // Rescales in the wider of the input's and the result's widths, then
  // truncates to the result's. Truncating loses nothing: the value fits
  // the result, by its digits or by the check.
  auto rescaled = [&](unsigned fromScale, unsigned wholeDigits) -> FailureOr<Value> {
    unsigned width = std::max(payload.getType().getIntOrFloatBitWidth(), to.getStorageWidth());
    if (to.getPrecision() - to.getScale() < wholeDigits) {
      if (castOp.getFailure() != CastFailureBehavior::Error)
        return refuse();
      APInt factor(128, 1);
      for (unsigned digit = fromScale; digit < to.getScale(); ++digit)
        factor *= 10;
      reportOverflow(overflows("meld_int128_product_fits", payload,
                               context_.constantOf(
                                   builder_.getIntegerAttr(builder_.getIntegerType(128), factor)),
                               to.getPrecision()),
                     {input});
    }
    Value value = rescale(payload, fromScale, to.getScale(), width);
    if (width == to.getStorageWidth())
      return value;
    return builder_.create<arith::TruncIOp>(loc_, toPayload, value).getResult();
  };

  if (from && to) {
    if (to.getScale() < from.getScale())
      return refuse();
    return rescaled(from.getScale(), from.getPrecision() - from.getScale());
  }

  // As many whole digits as the widest value of the integer has.
  if (to) {
    auto fromInt = dyn_cast<IntegerType>(payload.getType());
    if (!fromInt || fromInt.getWidth() == 1)
      return refuse();
    return rescaled(0,
                    llvm::toString(APInt::getSignedMaxValue(fromInt.getWidth()), 10, true).size());
  }

  // Dividing by the power of ten rounds once, so a value of up to 2^53
  // comes to the float nearest it.
  auto toFloat = dyn_cast<FloatType>(toPayload);
  if (!toFloat)
    return refuse();
  APFloat factor(toFloat.getFloatSemantics(), 1);
  for (unsigned digit = 0; digit < from.getScale(); ++digit)
    factor.multiply(APFloat(toFloat.getFloatSemantics(), 10), APFloat::rmNearestTiesToEven);
  Value converted;
  if (payload.getType().getIntOrFloatBitWidth() > 64) {
    Type i64 = builder_.getI64Type();
    Value low = builder_.create<arith::TruncIOp>(loc_, i64, payload);
    Value high = builder_.create<arith::TruncIOp>(
        loc_, i64,
        builder_.create<arith::ShRSIOp>(
            loc_, payload, context_.constantOf(builder_.getIntegerAttr(payload.getType(), 64))));
    LLVM::LLVMFuncOp callee = context_.runtimeFunction(
        toFloat.isF64() ? "meld_int128_to_double" : "meld_int128_to_float", toFloat, {i64, i64});
    converted = builder_.create<LLVM::CallOp>(loc_, callee, ValueRange{low, high}).getResult();
  } else {
    converted = builder_.create<arith::SIToFPOp>(loc_, toFloat, payload);
  }
  return builder_
      .create<arith::DivFOp>(loc_, converted,
                             context_.constantOf(builder_.getFloatAttr(toFloat, factor)))
      .getResult();
}

//===----------------------------------------------------------------------===//
// Overflow
//===----------------------------------------------------------------------===//

// Resulting function signature:
//   @<runtimeName>_i1(%lhs: i128, %rhs: i128, %bound: i128) -> i1
func::FuncOp RowExpressionEmitter::fitsFunc(StringRef runtimeName) {
  Type i1 = builder_.getI1Type(), i32 = builder_.getI32Type(), i64 = builder_.getI64Type();
  Type i128 = builder_.getIntegerType(128);
  return context_.emitOrLookupFunc(
      (runtimeName + "_i1").str(), builder_.getFunctionType({i128, i128, i128}, {i1}),
      [&](Block *entry) {
        SmallVector<Value> halves;
        for (Value value : entry->getArguments()) {
          halves.push_back(builder_.create<arith::TruncIOp>(loc_, i64, value));
          halves.push_back(builder_.create<arith::TruncIOp>(
              loc_, i64,
              builder_.create<arith::ShRSIOp>(
                  loc_, value, context_.constantOf(builder_.getIntegerAttr(i128, 64)))));
        }
        LLVM::LLVMFuncOp callee =
            context_.runtimeFunction(runtimeName, i32, {i64, i64, i64, i64, i64, i64});
        Value fits = builder_.create<LLVM::CallOp>(loc_, callee, halves).getResult();
        builder_.create<func::ReturnOp>(
            loc_, ValueRange{builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne, fits,
                                                            context_.zeroOf(i32))});
      });
}

namespace {

/// Whether `value` holds no more than a signed 64-bit integer does: it is
/// that narrow, or widened from something that is, or a constant that is.
bool isNarrow(Value value) {
  if (value.getType().getIntOrFloatBitWidth() <= 64)
    return true;
  if (auto extOp = value.getDefiningOp<arith::ExtSIOp>())
    return extOp.getIn().getType().getIntOrFloatBitWidth() <= 64;
  APInt constant;
  return matchPattern(value, m_ConstantInt(&constant)) && constant.getSignificantBits() <= 64;
}

} // namespace

// The bound is known here, so a sum is checked where it is made: two
// operands of no more than 38 digits each wrap 128 bits only when both
// have one sign and the sum the other, and short of that it fits when it
// is less in magnitude than the bound. A product of operands of 64 bits at
// most is exact in 128, so it is checked the same way. Only a product of
// wider ones goes to the runtime, which works it out in 256 bits.
Value RowExpressionEmitter::overflows(StringRef runtimeName, Value lhs, Value rhs,
                                      unsigned digits) {
  Type i128 = builder_.getIntegerType(128);
  auto widened = [&](Value value) -> Value {
    return value.getType() == i128 ? value : builder_.create<arith::ExtSIOp>(loc_, i128, value);
  };
  APInt power(128, 1);
  for (unsigned digit = 0; digit < digits; ++digit)
    power *= 10;
  Value bound = context_.constantOf(builder_.getIntegerAttr(i128, power));
  bool narrow = isNarrow(lhs) && isNarrow(rhs);
  bool product = runtimeName == "meld_int128_product_fits";

  if (product && !narrow) {
    Value fits = builder_
                     .create<func::CallOp>(loc_, fitsFunc(runtimeName),
                                           ValueRange{widened(lhs), widened(rhs), bound})
                     .getResult(0);
    return context_.negate(fits);
  }

  Value a = widened(lhs), b = widened(rhs);
  Value result = product ? builder_.create<arith::MulIOp>(loc_, a, b).getResult()
                         : builder_.create<arith::AddIOp>(loc_, a, b).getResult();
  Value negativeBound = context_.constantOf(builder_.getIntegerAttr(i128, -power));
  Value outside = builder_.create<arith::OrIOp>(
      loc_, builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sge, result, bound),
      builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::sle, result, negativeBound));
  if (product || narrow)
    return outside;
  Value zero = context_.zeroOf(i128);
  auto negative = [&](Value value) {
    return builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::slt, value, zero);
  };
  Value aNegative = negative(a);
  Value wrapped = builder_.create<arith::AndIOp>(
      loc_, builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq, aNegative, negative(b)),
      builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne, aNegative, negative(result)));
  return builder_.create<arith::OrIOp>(loc_, wrapped, outside);
}

void RowExpressionEmitter::checkFits(Call &call, StringRef runtimeName, Value lhs, Value rhs) {
  Value overflowed = overflows(runtimeName, lhs, rhs, *call.checkedDigits);
  call.overflowed =
      call.overflowed ? builder_.create<arith::OrIOp>(loc_, call.overflowed, overflowed).getResult()
                      : overflowed;
}

// Resulting function signature:
//   @meld_checked_<name>_i<N>(%lhs: iN, %rhs: iN) -> (iN, i1)
func::FuncOp RowExpressionEmitter::checkedIntegerFunc(StringRef name, IntegerType type) {
  Type i1 = builder_.getI1Type();
  return context_.emitOrLookupFunc(
      (Twine("meld_checked_") + name + "_i" + Twine(type.getWidth())).str(),
      builder_.getFunctionType({type, type}, {type, i1}), [&](Block *entry) {
        Value lhs = entry->getArgument(0), rhs = entry->getArgument(1);
        Type pair = LLVM::LLVMStructType::getLiteral(builder_.getContext(), {type, i1});
        Value both;
        if (name == "add")
          both = builder_.create<LLVM::SAddWithOverflowOp>(loc_, pair, lhs, rhs);
        else if (name == "subtract")
          both = builder_.create<LLVM::SSubWithOverflowOp>(loc_, pair, lhs, rhs);
        else if (name == "multiply")
          both = builder_.create<LLVM::SMulWithOverflowOp>(loc_, pair, lhs, rhs);
        else
          fatal(Twine("'") + name + "' is not checked for integer overflow");
        builder_.create<func::ReturnOp>(
            loc_, ValueRange{builder_.create<LLVM::ExtractValueOp>(loc_, both, 0),
                             builder_.create<LLVM::ExtractValueOp>(loc_, both, 1)});
      });
}

// Resulting function signature:
//   @meld_report_overflow_if(%overflowed: i1, %status: !llvm.ptr)
func::FuncOp RowExpressionEmitter::reportOverflowFunc() {
  Type pointer = context_.statusPointer().getType();
  return context_.emitOrLookupFunc(
      "meld_report_overflow_if", builder_.getFunctionType({builder_.getI1Type(), pointer}, {}),
      [&](Block *entry) {
        auto ifOp = builder_.create<scf::IfOp>(loc_, entry->getArgument(0));
        {
          OpBuilder::InsertionGuard guard(builder_);
          builder_.setInsertionPointToStart(ifOp.thenBlock());
          LLVM::LLVMFuncOp callee = context_.runtimeFunction(
              "meld_report_overflow", LLVM::LLVMVoidType::get(builder_.getContext()), {pointer});
          builder_.create<LLVM::CallOp>(loc_, callee, ValueRange{entry->getArgument(1)});
        }
        builder_.create<func::ReturnOp>(loc_);
      });
}

void RowExpressionEmitter::reportOverflow(Value overflowed, ArrayRef<FieldValue> arguments) {
  if (Value isNull = isAnyNull(arguments))
    overflowed = builder_.create<arith::AndIOp>(loc_, overflowed, context_.negate(isNull));
  builder_.create<func::CallOp>(loc_, reportOverflowFunc(),
                                ValueRange{overflowed, context_.statusPointer()});
}

//===----------------------------------------------------------------------===//
// Dates
//===----------------------------------------------------------------------===//

// Substrait's `extract` names the part of the date it takes first.
FailureOr<FieldValue> RowExpressionEmitter::emitExtract(const Call &call) {
  std::optional<StringRef> component = CallOp(call.op).getEnumArgument(0);
  if (!component)
    fatal("'extract' names the part of the date it takes first");
  if (*component != "YEAR")
    return call.emitError() << "no lowering for 'extract' of " << *component;
  // DuckDB holds its infinities as the last day a date holds and its
  // negation, and the year of either is NULL.
  if (!call.resultNullable)
    return call.emitError() << "'extract' of YEAR answers NULL for an infinite date, so it "
                               "answers a type admitting NULL";

  Value days = call.operands[0];
  Type i64 = builder_.getI64Type();
  LLVM::LLVMFuncOp callee =
      context_.runtimeFunction("meld_year_of_date", i64, {builder_.getI32Type()});
  Value year = builder_.create<LLVM::CallOp>(loc_, callee, ValueRange{days}).getResult();
  auto isDay = [&](int32_t day) -> Value {
    return builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::eq, days,
                                          context_.constantOf(builder_.getI32IntegerAttr(day)));
  };
  constexpr int32_t infinity = std::numeric_limits<int32_t>::max();
  Value infinite = builder_.create<arith::OrIOp>(loc_, isDay(infinity), isDay(-infinity));
  FieldValue result = withStrictNullFlag(call, year);
  result.isNull = builder_.create<arith::OrIOp>(loc_, result.isNull, infinite);
  return result;
}

FailureOr<FieldValue> RowExpressionEmitter::emitCall(CallOp callOp) {
  auto functionOp = context_.planSymbols().lookup<FunctionOp>(callOp.getCallee());
  if (!functionOp)
    return callOp.emitError() << "callee is not declared in this plan";

  // Substrait spells a function as a name and the signature it resolved
  // against. The name says what to compute; the operand types already say
  // what to compute it on, so the signature is not read back.
  StringRef key = functionOp.getName();
  StringRef name = key.take_front(key.find(':'));
  if (name == "and" || name == "or")
    return emitAndOr(callOp, name == "and");

  SmallVector<FieldValue> arguments;
  for (Value operand : callOp.getArguments()) {
    auto argument = lookupOrEmit(operand);
    if (failed(argument))
      return failure();
    arguments.push_back(*argument);
  }
  auto operands =
      llvm::map_to_vector(arguments, [](const FieldValue &value) { return value.payload; });
  Call call{callOp,
            name,
            arguments,
            operands,
            isa<NullableType>(callOp.getResult().getType()),
            !operands.empty() && isa<FloatType>(operands.front().getType())};

  if (name == "is_null" || name == "is_not_null")
    return emitNullTest(call);
  if (llvm::any_of(callOp.getArguments(), [](Value argument) {
        return isa<VarcharType>(valueTypeOf(argument.getType()));
      }))
    return emitStringCall(call);
  if (failed(checkDictStringCall(callOp, name)) || failed(alignDecimalOperands(call)))
    return failure();

  if (name == "add" || name == "subtract" || name == "multiply" || name == "divide")
    return emitArithmetic(call);
  if (name == "equal" || name == "not_equal" || name == "is_not_distinct_from" || name == "lt" ||
      name == "lte" || name == "gt" || name == "gte")
    return emitComparison(call);
  if (name == "between")
    return emitBetween(call);
  if (name == "not")
    return emitNot(call);
  if (name == "extract")
    return emitExtract(call);
  return callOp.emitError() << "no lowering for the function '" << key << "'";
}

//===----------------------------------------------------------------------===//
// Casts and conditionals
//===----------------------------------------------------------------------===//

FailureOr<FieldValue> RowExpressionEmitter::emitCast(CastOp castOp) {
  auto found = lookupOrEmit(castOp.getInput());
  if (failed(found))
    return failure();
  FieldValue input = *found;
  Type from = context_.payloadType(castOp.getInput().getType());
  Type to = context_.payloadType(castOp.getResult().getType());

  Value payload = input.payload;
  if (decimalOf(castOp.getInput().getType()) || decimalOf(castOp.getResult().getType())) {
    auto cast = castDecimal(castOp, input);
    if (failed(cast))
      return failure();
    payload = *cast;
  } else if (from != to) {
    auto fromInt = dyn_cast<IntegerType>(from);
    auto toInt = dyn_cast<IntegerType>(to);
    auto fromFloat = dyn_cast<FloatType>(from);
    auto toFloat = dyn_cast<FloatType>(to);

    if (fromInt && toInt && toInt.getWidth() > fromInt.getWidth()) {
      payload = builder_.create<arith::ExtSIOp>(loc_, to, payload);
    } else if (fromInt && toInt && toInt.getWidth() > 1 &&
               castOp.getFailure() == CastFailureBehavior::Error) {
      // Each row is checked: a value that does not come back from the
      // narrower type unchanged did not fit it, and is reported as an
      // overflow.
      payload = builder_.create<arith::TruncIOp>(loc_, to, input.payload);
      Value restored = builder_.create<arith::ExtSIOp>(loc_, from, payload);
      reportOverflow(
          builder_.create<arith::CmpIOp>(loc_, arith::CmpIPredicate::ne, restored, input.payload),
          {input});
    } else if (fromInt && toFloat)
      payload = builder_.create<arith::SIToFPOp>(loc_, to, payload);
    else if (fromFloat && toFloat && toFloat.getWidth() > fromFloat.getWidth())
      payload = builder_.create<arith::ExtFOp>(loc_, to, payload);
    else
      // Narrowing is where a cast can fail, and its failure behaviour has to
      // be honoured rather than assumed away.
      return castOp.emitError() << "no lowering for a cast from " << castOp.getInput().getType()
                                << " to " << castOp.getResult().getType();
  }

  if (!isa<NullableType>(castOp.getResult().getType()))
    return FieldValue{payload, Value()};
  return FieldValue{payload, input.nullable() ? input.isNull : context_.constantFalse()};
}

SmallVector<Type> RowExpressionEmitter::packedIfThenResultTypes(IfThenOp ifThenOp) {
  Type resultType = ifThenOp.getResult().getType();
  SmallVector<Type> types{context_.payloadType(resultType)};
  if (isa<NullableType>(resultType))
    types.push_back(builder_.getI1Type());
  return types;
}

SmallVector<Value> RowExpressionEmitter::packIfThenResult(IfThenOp ifThenOp, FieldValue value) {
  SmallVector<Value> packed{value.payload};
  if (isa<NullableType>(ifThenOp.getResult().getType()))
    packed.push_back(value.nullable() ? value.isNull : context_.constantFalse());
  return packed;
}

FailureOr<SmallVector<Value>> RowExpressionEmitter::emitClause(IfThenOp ifThenOp, unsigned clause) {
  if (clause == ifThenOp.getNumClauses()) {
    auto otherwise = emitScalarRegion(ifThenOp.getOtherwise(), {});
    if (failed(otherwise))
      return failure();
    return packIfThenResult(ifThenOp, *otherwise);
  }

  auto condition = emitScalarRegion(ifThenOp.getCondition(clause), {});
  if (failed(condition))
    return failure();

  // A NULL condition does not hold, exactly as a filter's does not.
  auto ifOp = builder_.create<scf::IfOp>(loc_, packedIfThenResultTypes(ifThenOp),
                                         trueAndNotNull(*condition),
                                         /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(builder_);

    builder_.setInsertionPointToStart(ifOp.thenBlock());
    auto taken = emitScalarRegion(ifThenOp.getValue(clause), {});
    if (failed(taken))
      return failure();
    builder_.create<scf::YieldOp>(loc_, packIfThenResult(ifThenOp, *taken));

    builder_.setInsertionPointToStart(ifOp.elseBlock());
    auto rest = emitClause(ifThenOp, clause + 1);
    if (failed(rest))
      return failure();
    builder_.create<scf::YieldOp>(loc_, *rest);
  }
  return SmallVector<Value>(ifOp.getResults());
}

// The arms are regions so that only the ones reached are evaluated, which is
// what nesting them in `scf.if` keeps.
FailureOr<FieldValue> RowExpressionEmitter::emitIfThen(IfThenOp ifThenOp) {
  auto packed = emitClause(ifThenOp, 0);
  if (failed(packed))
    return failure();
  bool resultNullable = isa<NullableType>(ifThenOp.getResult().getType());
  return FieldValue{(*packed)[0], resultNullable ? (*packed)[1] : Value()};
}

//===----------------------------------------------------------------------===//
// Operations and regions
//===----------------------------------------------------------------------===//

/// Whether a call `value` is an argument of has a `!meld.varchar` among its
/// arguments.
static bool comparedWithVarchar(Value value) {
  return llvm::any_of(value.getUsers(), [](Operation *user) {
    auto callOp = dyn_cast<CallOp>(user);
    return callOp && llvm::any_of(callOp.getArguments(), [](Value argument) {
             return isa<VarcharType>(valueTypeOf(argument.getType()));
           });
  });
}

FailureOr<FieldValue> RowExpressionEmitter::emitOp(Operation *op) {
  if (auto literalOp = dyn_cast<LiteralOp>(op)) {
    auto value = cast<TypedAttr>(literalOp.getValue());
    // A date is represented as the count of days from 1970-01-01.
    if (auto dateValue = dyn_cast<DateAttr>(value))
      value = builder_.getI32IntegerAttr(dateValue.getDays());
    if (auto decimalValue = dyn_cast<DecimalAttr>(value))
      value = builder_.getIntegerAttr(context_.payloadType(decimalValue.getType()),
                                      decimalValue.getUnscaled());
    // A string is a code: of the domain it is compared against, and of the
    // dictionary bound to that domain. One the dictionary does not hold
    // gets `notInDictionary`, which no code equals, so a comparison
    // against it finds nothing.
    if (auto text = dyn_cast<StringConstantAttr>(value)) {
      StringRef domain = domainOfStringConstant(literalOp.getResult());
      // One compared against strings held as they are is a view of its
      // own bytes, which the literal buffer carries.
      if (domain.empty() && comparedWithVarchar(literalOp.getResult()))
        return FieldValue{context_.getLiteral(literalOp, value), Value()};
      if (domain.empty())
        return literalOp.emitError()
               << "a string compared against nothing stored as codes, so it is of no domain";
      const Dictionary *dictionary = context_.dictionaryFor(domain);
      if (!dictionary)
        return literalOp.emitError() << "no dictionary bound to domain '" << domain << "'";
      value = builder_.getI32IntegerAttr(dictionary->encode(text.getValue()));
    }
    return FieldValue{context_.getLiteral(literalOp, value), Value()};
  }

  if (auto nullOp = dyn_cast<NullOp>(op))
    return FieldValue{context_.zeroOf(context_.payloadType(nullOp.getResult().getType())),
                      context_.constantTrue()};

  if (auto callOp = dyn_cast<CallOp>(op))
    return emitCall(callOp);

  if (auto castOp = dyn_cast<CastOp>(op))
    return emitCast(castOp);

  if (auto ifThenOp = dyn_cast<IfThenOp>(op))
    return emitIfThen(ifThenOp);

  return op->emitError() << "no lowering for this operation";
}

FailureOr<SmallVector<FieldValue>> RowExpressionEmitter::emitRegion(Region &region,
                                                                    ArrayRef<FieldValue> inputs) {
  Scope scope(*this);

  Block &block = region.front();
  for (auto [argument, input] : llvm::zip_equal(block.getArguments(), inputs))
    bind(argument, input);

  SmallVector<FieldValue> yielded;
  for (Value value : cast<YieldOp>(block.getTerminator()).getValues()) {
    auto emitted = lookupOrEmit(value);
    if (failed(emitted))
      return failure();
    yielded.push_back(*emitted);
  }
  return yielded;
}

FailureOr<FieldValue> RowExpressionEmitter::lookupOrEmit(Value value) {
  if (auto bound = bindings_.find(value); bound != bindings_.end())
    return bound->second;
  Operation *op = value.getDefiningOp();
  if (!op)
    fatal("a block argument is bound before its region is emitted");
  auto emitted = emitOp(op);
  if (failed(emitted))
    return failure();
  bind(value, *emitted);
  return *emitted;
}

FailureOr<FieldValue> RowExpressionEmitter::emitScalarRegion(Region &region,
                                                             ArrayRef<FieldValue> inputs) {
  auto values = emitRegion(region, inputs);
  if (failed(values))
    return failure();
  // Checked in release too: the verifier settles this, so a violation is a
  // bug here rather than in the input, and reading a value that is not there
  // is worse than stopping.
  if (values->size() != 1)
    llvm::report_fatal_error("a verified region of this shape yields one value");
  return values->front();
}
