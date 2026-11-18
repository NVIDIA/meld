//===- RowExpressionEmitter.h - Expressions over one row --------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What a row of registers is rewritten into: the functions a plan calls,
// the casts between types, and the conditionals that pick among values.
// Nothing here touches memory or knows where the row came from, and a
// NULL is carried beside every value rather than stood for by one.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_LIB_CONVERSION_ROWEXPRESSIONEMITTER_H
#define MELD_LIB_CONVERSION_ROWEXPRESSIONEMITTER_H

#include "EmitContext.h"

#include "meld/Dialect/Meld/IR/MeldOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::meld {

/// Computes the expressions of a plan over a row the caller has already
/// read, holding what each of the region's values came to. Every value one
/// of these reaches for comes from that one row; combining values across
/// rows is what the aggregation layer above is for.
class RowExpressionEmitter {
public:
  explicit RowExpressionEmitter(EmitContext &context)
      : context_(context), builder_(context.builder()), loc_(context.loc()) {}

  /// Evaluates `region` with `inputs` bound to its block arguments and
  /// returns what it yields. Bindings made inside are dropped afterwards,
  /// but those already in scope stay: an arm of a conditional sees the row
  /// the region around it is computing.
  FailureOr<SmallVector<FieldValue>> emitRegion(Region &region, ArrayRef<FieldValue> inputs);

  /// Evaluates a region the verifier pins to a single yielded value, which
  /// is every arm of a conditional and every filter's condition.
  FailureOr<FieldValue> emitScalarRegion(Region &region, ArrayRef<FieldValue> inputs);

  /// Emits one operation and answers with the value it computes.
  FailureOr<FieldValue> emitOp(Operation *op);

  /// What a condition has to be for the thing it guards to happen, a NULL
  /// counting as false.
  Value trueAndNotNull(FieldValue value);

  /// Bindings made and dropped together: those of a branch, which are not
  /// there past it, and those of the one region that is not all
  /// expressions, an aggregation's measures, which its caller reads itself
  /// rather than through `emitRegion`.
  class Scope {
  public:
    explicit Scope(RowExpressionEmitter &emitter)
        : emitter_(emitter), enclosing_(emitter.bindings_) {}
    ~Scope() { emitter_.bindings_ = std::move(enclosing_); }

    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

  private:
    RowExpressionEmitter &emitter_;
    DenseMap<Value, FieldValue> enclosing_;
  };

  void bind(Value value, FieldValue bound) { bindings_[value] = bound; }

  /// The binding of `value`, emitting its defining op and binding the result
  /// where there is none yet. Bindings are scoped, so a value first emitted
  /// inside a branch is emitted again when asked for past it.
  FailureOr<FieldValue> lookupOrEmit(Value value);

private:
  /// A call as the lowering of one reads it: the operation, the name of the
  /// callee with the resolved signature stripped, and the arguments both as
  /// the loop carries them and as bare payloads.
  struct Call {
    CallOp op;
    StringRef name;
    SmallVector<FieldValue> arguments;
    SmallVector<Value> operands;
    bool resultNullable;
    bool isFloat;
    /// The digits a decimal result holds where the call can come to more,
    /// and so is checked; and whether a check found that it did.
    std::optional<unsigned> checkedDigits = std::nullopt;
    Value overflowed = {};

    /// An error against the call. The handle is a pointer, so reporting
    /// through it leaves the call itself untouched.
    InFlightDiagnostic emitError() const { return CallOp(op).emitError(); }
  };

  FailureOr<FieldValue> emitCall(CallOp callOp);

  /// Brings the decimal operands of `call` to the one scale and width the
  /// call computes in, after which they are integers like any other. A
  /// call of no decimals is left as it is.
  LogicalResult alignDecimalOperands(Call &call);

  /// `value`, an unscaled decimal of scale `fromScale`, as one of scale
  /// `toScale` held in `width` bits.
  Value rescale(Value value, unsigned fromScale, unsigned toScale, unsigned width);

  /// Whether `lhs` and `rhs`, integers of at most 128 bits, come to fewer
  /// than `digits` digits under `runtimeName`, one of Runtime/Decimals.h's
  /// `meld_int128_*_fits`; noted on `call` if not.
  void checkFits(Call &call, StringRef runtimeName, Value lhs, Value rhs);
  func::FuncOp fitsFunc(StringRef runtimeName);

  /// Whether `lhs` and `rhs`, combined as `runtimeName` combines them, come
  /// to more than `digits` digits.
  Value overflows(StringRef runtimeName, Value lhs, Value rhs, unsigned digits);

  /// Integer `add`, `subtract` or `multiply`, `name`, of two `type`s, and
  /// whether it wrapped.
  func::FuncOp checkedIntegerFunc(StringRef name, IntegerType type);

  /// Reports in the unit's status `overflowed`, computed over `arguments`,
  /// on a row where no argument is NULL.
  void reportOverflow(Value overflowed, ArrayRef<FieldValue> arguments);
  func::FuncOp reportOverflowFunc();

  /// `input`'s payload cast as `castOp` asks, a decimal on one side or
  /// both.
  FailureOr<Value> castDecimal(CastOp castOp, FieldValue input);

  /// `value` with the NULL flag a strict function gives its result.
  FieldValue withStrictNullFlag(const Call &call, Value value);

  /// The error a call of the wrong length gets.
  InFlightDiagnostic wrongArity(const Call &call, unsigned expected);

  /// The two operands compared under the predicate their type calls for.
  Value compareOperands(const Call &call, arith::CmpIPredicate intPredicate,
                        arith::CmpFPredicate floatPredicate);

  FailureOr<FieldValue> emitArithmetic(const Call &call);
  /// Substrait's `is_null` and `is_not_null`.
  FailureOr<FieldValue> emitNullTest(const Call &call);
  FailureOr<FieldValue> emitComparison(const Call &call);
  FailureOr<FieldValue> emitBetween(const Call &call);
  FailureOr<FieldValue> emitNot(const Call &call);
  FailureOr<FieldValue> emitAndOr(CallOp callOp, bool isAnd);

  /// As `lookupOrEmit`, but what it emits runs only where `skip` does not
  /// hold.
  FailureOr<FieldValue> lookupOrEmitUnless(Value value, Value skip);

  /// Substrait's `extract` of a part of a date, through the runtime's
  /// Dates.h.
  FailureOr<FieldValue> emitExtract(const Call &call);

  /// A call over strings, from StringExpressions.cpp.
  FailureOr<FieldValue> emitStringCall(const Call &call);

  /// The `i32` the runtime's `name`, one of Runtime/Strings.h, answers for
  /// two strings.
  Value callStringRuntime(StringRef name, Value lhs, Value rhs);

  /// Whether `lhs` sorts before, with or after `rhs`, as an `i32` below,
  /// at or above zero, as `meld_compare_strings` orders them.
  Value compareStrings(Value lhs, Value rhs);

  /// Whether `lhs` and `rhs` hold the same bytes, looking at none of them
  /// when their lengths differ. The lengths are compared in a function of
  /// the unit's own, which LLVM may inline, so that strings of different
  /// lengths do not cost a call into the runtime.
  Value equalStrings(Value lhs, Value rhs);
  func::FuncOp equalStringsFunc();

  /// Whether `text` matches `pattern` as the runtime's `runtimeName` has
  /// it, which is one of Runtime/Strings.h.
  Value matchStrings(StringRef runtimeName, Value text, Value pattern);

  /// Whether `text` starts with `end`, or ends with it, through a function
  /// of the unit's own that LLVM may inline, so that a text shorter than
  /// `end` costs no call into the runtime.
  Value endsAs(Value text, Value end, bool atStart);
  func::FuncOp endsAsFunc(bool atStart);

  /// DuckDB's `substring`, as a view of the bytes the string already has.
  FieldValue emitSubstring(const Call &call);

  FailureOr<FieldValue> emitCast(CastOp castOp);
  FailureOr<FieldValue> emitIfThen(IfThenOp ifThenOp);

  /// The types an `scf.if` standing in for `ifThenOp` yields: the payload,
  /// and the NULL flag when the operation's result admits one.
  SmallVector<Type> packedIfThenResultTypes(IfThenOp ifThenOp);

  /// `value` as an arm of that `scf.if` yields it, matching
  /// `packedIfThenResultTypes`.
  SmallVector<Value> packIfThenResult(IfThenOp ifThenOp, FieldValue value);

  /// Emits clause `clause` of `ifThenOp` and the clauses after it as nested
  /// `scf.if`s, the else arm innermost, and returns what the outermost
  /// yields.
  FailureOr<SmallVector<Value>> emitClause(IfThenOp ifThenOp, unsigned clause);

  /// The NULL flag of a strict function: NULL when any argument is, and
  /// nothing at all when no argument can be.
  Value isAnyNull(ArrayRef<FieldValue> arguments);

  EmitContext &context_;
  OpBuilder &builder_;
  Location &loc_;

  DenseMap<Value, FieldValue> bindings_;
};

} // namespace mlir::meld

#endif // MELD_LIB_CONVERSION_ROWEXPRESSIONEMITTER_H
