//===- AggregateCombine.cpp - Folding what the calls left behind -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/AggregateCombine.h"

#include <cmath>
#include <limits>
#include <type_traits>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Combining is not repeating: a count of counts is their sum, which is
/// why one fold serves both.
struct AddFold {
  template <typename CType> CType operator()(CType running, CType value) const {
    return static_cast<CType>(running + value);
  }
};

/// The lesser or the greater of the two, propagating NaN and negative
/// zero.
template <bool IsMin> struct ExtremeFold {
  template <typename CType> CType operator()(CType running, CType value) const {
    if constexpr (std::is_floating_point_v<CType>) {
      if (std::isnan(running) || std::isnan(value))
        return std::numeric_limits<CType>::quiet_NaN();
      if (running == 0 && value == 0)
        return std::signbit(running) == IsMin ? running : value;
    }
    bool below = value < running;
    return below == IsMin ? value : running;
  }
};

template <typename Fold> class NamedCombine : public ElementwiseCombine<Fold> {
public:
  explicit NamedCombine(StringRef name) : name_(name) {}
  StringRef name() const override { return name_; }

private:
  StringRef name_;
};

} // namespace

const AggregateCombine *mlir::meld::aggregateCombineFor(StringRef name) {
  static const NamedCombine<AddFold> sum("sum");
  static const NamedCombine<AddFold> count("count");
  static const NamedCombine<ExtremeFold<true>> least("min");
  static const NamedCombine<ExtremeFold<false>> greatest("max");
  static const AggregateCombine *const combines[] = {&sum, &count, &least, &greatest};

  for (const AggregateCombine *combine : combines)
    if (combine->name() == name)
      return combine;
  return nullptr;
}
