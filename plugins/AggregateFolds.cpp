//===- AggregateFolds.cpp - The aggregates Meld folds with ------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "Builtins.h"

#include "meld/Conversion/AggregateFold.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

class SumFold : public AggregateFold {
public:
  StringRef name() const override { return "sum"; }

  Value identity(EmitSite &site, Type payload) const override { return site.zeroOf(payload); }

  Value emitFold(EmitSite &site, Value running, Value value, Value) const override {
    OpBuilder &builder = site.builder();
    if (isa<FloatType>(running.getType()))
      return builder.create<arith::AddFOp>(site.loc(), running, value);
    return builder.create<arith::AddIOp>(site.loc(), running, value);
  }

  std::optional<LLVM::AtomicBinOp> atomicFold(Type payload) const override {
    return isa<FloatType>(payload) ? LLVM::AtomicBinOp::fadd : LLVM::AtomicBinOp::add;
  }
};

class CountFold : public AggregateFold {
public:
  StringRef name() const override { return "count"; }
  bool foldsValue() const override { return false; }

  /// A count of no rows is zero rather than NULL, so there is nothing for
  /// a flag to say.
  bool tracksSeen() const override { return false; }

  Value identity(EmitSite &site, Type payload) const override { return site.zeroOf(payload); }

  Value emitFold(EmitSite &site, Value running, Value, Value) const override {
    return site.builder().create<arith::AddIOp>(site.loc(), running, site.oneOf(running.getType()));
  }

  std::optional<LLVM::AtomicBinOp> atomicFold(Type) const override {
    return LLVM::AtomicBinOp::add;
  }
};

/// MIN and MAX, which part ways only over which way they compare.
///
/// A NaN orders above every number, as it does in DuckDB, Presto and
/// Spark: the greatest of values with a NaN among them is the NaN, and the
/// least is a NaN only where every value is one. The greatest is then the
/// NaN-propagating maximum and the least the NaN-ignoring minimum.
class ExtremeFold : public AggregateFold {
public:
  explicit ExtremeFold(bool wantLeast) : wantLeast_(wantLeast) {}

  StringRef name() const override { return wantLeast_ ? "min" : "max"; }

  Value identity(EmitSite &site, Type payload) const override {
    OpBuilder &builder = site.builder();
    if (auto floatType = dyn_cast<FloatType>(payload)) {
      // A least starts at a NaN rather than an infinity, since the minimum
      // ignoring NaN passes over it: a group whose values are all NaN
      // answers one, where starting at an infinity would answer that.
      const llvm::fltSemantics &semantics = floatType.getFloatSemantics();
      return site.constantOf(builder.getFloatAttr(
          floatType, wantLeast_ ? APFloat::getQNaN(semantics)
                                : APFloat::getInf(semantics, /*Negative=*/true)));
    }

    auto intType = cast<IntegerType>(payload);
    APInt far = wantLeast_ ? APInt::getSignedMaxValue(intType.getWidth())
                           : APInt::getSignedMinValue(intType.getWidth());
    return site.constantOf(builder.getIntegerAttr(intType, far));
  }

  Value emitFold(EmitSite &site, Value running, Value value, Value seen) const override {
    OpBuilder &builder = site.builder();

    // The value it would take if this were not the first row it has seen.
    Value against;
    {
      EmitSite::Scope scope(site, "against");
      Location loc = site.loc();
      against =
          isa<FloatType>(running.getType())
              ? (wantLeast_ ? builder.create<arith::MinNumFOp>(loc, running, value).getResult()
                            : builder.create<arith::MaximumFOp>(loc, running, value).getResult())
              : (wantLeast_ ? builder.create<arith::MinSIOp>(loc, running, value).getResult()
                            : builder.create<arith::MaxSIOp>(loc, running, value).getResult());
    }

    // The first value seen is the answer so far: there is nothing to
    // compare it against, and the identity is the wrong thing to.
    return builder.create<arith::SelectOp>(site.loc(), seen, against, value);
  }

  std::optional<LLVM::AtomicBinOp> atomicFold(Type payload) const override {
    if (isa<FloatType>(payload))
      return wantLeast_ ? LLVM::AtomicBinOp::fmin : LLVM::AtomicBinOp::fmaximum;
    return wantLeast_ ? LLVM::AtomicBinOp::min : LLVM::AtomicBinOp::max;
  }

private:
  bool wantLeast_;
};

} // namespace

void mlir::meld::registerBuiltinAggregateFolds() {
  static const SumFold sum;
  static const CountFold count;
  static const ExtremeFold least(/*wantLeast=*/true);
  static const ExtremeFold greatest(/*wantLeast=*/false);

  const AggregateFold *const builtIn[] = {&sum, &count, &least, &greatest};
  for (const AggregateFold *fold : builtIn)
    registerAggregateFold(fold);
}
