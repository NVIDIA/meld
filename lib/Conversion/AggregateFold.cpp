//===- AggregateFold.cpp - What an aggregate does to a value ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Conversion/AggregateFold.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace mlir::meld;

namespace {

class SumFold : public AggregateFold {
public:
  StringRef name() const override { return "sum"; }

  Value identity(FoldContext &context, Type payload) const override {
    return context.zeroOf(payload);
  }

  Value emitFold(FoldContext &context, Value running, Value value, Value) const override {
    OpBuilder &builder = context.builder();
    if (isa<FloatType>(running.getType()))
      return builder.create<arith::AddFOp>(context.loc(), running, value);
    return builder.create<arith::AddIOp>(context.loc(), running, value);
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

  Value identity(FoldContext &context, Type payload) const override {
    return context.zeroOf(payload);
  }

  Value emitFold(FoldContext &context, Value running, Value, Value) const override {
    return context.builder().create<arith::AddIOp>(context.loc(), running,
                                                   context.oneOf(running.getType()));
  }

  std::optional<LLVM::AtomicBinOp> atomicFold(Type) const override {
    return LLVM::AtomicBinOp::add;
  }
};

/// MIN and MAX, which part ways only over which way they compare.
class ExtremeFold : public AggregateFold {
public:
  explicit ExtremeFold(bool wantLeast) : wantLeast_(wantLeast) {}

  StringRef name() const override { return wantLeast_ ? "min" : "max"; }

  Value identity(FoldContext &context, Type payload) const override {
    OpBuilder &builder = context.builder();
    if (auto floatType = dyn_cast<FloatType>(payload))
      return context.constantOf(builder.getFloatAttr(
          floatType, APFloat::getInf(floatType.getFloatSemantics(), /*Negative=*/!wantLeast_)));

    auto intType = cast<IntegerType>(payload);
    APInt far = wantLeast_ ? APInt::getSignedMaxValue(intType.getWidth())
                           : APInt::getSignedMinValue(intType.getWidth());
    return context.constantOf(builder.getIntegerAttr(intType, far));
  }

  Value emitFold(FoldContext &context, Value running, Value value, Value seen) const override {
    OpBuilder &builder = context.builder();
    Location loc = context.loc();

    Value against =
        isa<FloatType>(running.getType())
            ? (wantLeast_ ? builder.create<arith::MinimumFOp>(loc, running, value).getResult()
                          : builder.create<arith::MaximumFOp>(loc, running, value).getResult())
            : (wantLeast_ ? builder.create<arith::MinSIOp>(loc, running, value).getResult()
                          : builder.create<arith::MaxSIOp>(loc, running, value).getResult());

    // The first value seen is the answer so far: there is nothing to
    // compare it against, and the identity is the wrong thing to.
    return builder.create<arith::SelectOp>(loc, seen, against, value);
  }

  std::optional<LLVM::AtomicBinOp> atomicFold(Type payload) const override {
    // NB: Use the NaN-propagating extremes for floating point numbers.
    if (isa<FloatType>(payload))
      return wantLeast_ ? LLVM::AtomicBinOp::fminimum : LLVM::AtomicBinOp::fmaximum;
    return wantLeast_ ? LLVM::AtomicBinOp::min : LLVM::AtomicBinOp::max;
  }

private:
  bool wantLeast_;
};

/// The aggregates there are, by name, never torn down because what is
/// registered from outside may outlive a static of this library.
llvm::StringMap<const AggregateFold *> &registry() {
  static auto *folds = [] {
    static const SumFold sum;
    static const CountFold count;
    static const ExtremeFold least(/*wantLeast=*/true);
    static const ExtremeFold greatest(/*wantLeast=*/false);
    const AggregateFold *const builtIn[] = {&sum, &count, &least, &greatest};

    auto *registered = new llvm::StringMap<const AggregateFold *>;
    for (const AggregateFold *fold : builtIn)
      registered->insert({fold->name(), fold});
    return registered;
  }();
  return *folds;
}

} // namespace

void mlir::meld::registerAggregateFold(const AggregateFold *fold) {
  registry()[fold->name()] = fold;
}

const AggregateFold *mlir::meld::aggregateFoldFor(StringRef name) {
  llvm::StringMap<const AggregateFold *> &folds = registry();
  auto found = folds.find(name);
  return found == folds.end() ? nullptr : found->second;
}
