//===- AggregateCombine.h - Folding what the calls left behind --*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_AGGREGATECOMBINE_H
#define MELD_EXECUTION_AGGREGATECOMBINE_H

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>

namespace mlir::meld {

/// How two calls' running values fold into one. Stateless, and shared by
/// every measure column that folds this way.
class AggregateCombine {
public:
  virtual ~AggregateCombine() = default;

  /// The bare Substrait name it answers to.
  virtual StringRef name() const = 0;

  /// `value` folded into `running`, one overload per type a measure
  /// column is held in. Both belong to a group that has seen a value: the
  /// first one a group sees is taken as it stands.
  virtual int8_t combine(int8_t running, int8_t value) const = 0;
  virtual int16_t combine(int16_t running, int16_t value) const = 0;
  virtual int32_t combine(int32_t running, int32_t value) const = 0;
  virtual int64_t combine(int64_t running, int64_t value) const = 0;
  /// A decimal of more than 18 digits.
  virtual __int128 combine(__int128 running, __int128 value) const = 0;
  virtual float combine(float running, float value) const = 0;
  virtual double combine(double running, double value) const = 0;
};

/// A combining written once over any value type, which every one of
/// Meld's own is.
template <typename Fold> class ElementwiseCombine : public AggregateCombine {
public:
  int8_t combine(int8_t running, int8_t value) const final { return Fold{}(running, value); }
  int16_t combine(int16_t running, int16_t value) const final { return Fold{}(running, value); }
  int32_t combine(int32_t running, int32_t value) const final { return Fold{}(running, value); }
  int64_t combine(int64_t running, int64_t value) const final { return Fold{}(running, value); }
  __int128 combine(__int128 running, __int128 value) const final { return Fold{}(running, value); }
  float combine(float running, float value) const final { return Fold{}(running, value); }
  double combine(double running, double value) const final { return Fold{}(running, value); }
};

void registerAggregateCombine(const AggregateCombine *combining);

/// The combining the bare Substrait function name `name` asks for, or
/// null where no aggregate answers to it.
const AggregateCombine *aggregateCombineFor(StringRef name);

} // namespace mlir::meld

#endif // MELD_EXECUTION_AGGREGATECOMBINE_H
