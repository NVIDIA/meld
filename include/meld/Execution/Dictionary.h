//===- Dictionary.h - The strings a column's codes stand for ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_DICTIONARY_H
#define MELD_EXECUTION_DICTIONARY_H

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <memory>
#include <string_view>

namespace mlir::meld {

/// The code of a string not in the dictionary.
constexpr int32_t notInDictionary = -1;

/// The strings a dictionary-encoded column's codes stand for.
///
/// A dictionary serves a *domain* rather than a column: two columns encoded
/// against one domain give the same string the same code. This will be useful
/// for joins between columns encoded against the same domain.
class Dictionary {
public:
  virtual ~Dictionary() = default;

  virtual StringRef domain() const = 0;

  /// How many strings the dictionary holds.
  virtual int64_t size() const = 0;

  /// The code for `value`, or `notInDictionary` when not in the dictionary.
  virtual int32_t encode(std::string_view value) const = 0;

  /// The string `code` stands for. Here, `notInDictionary` would be invalid.
  /// Returns a view since the dictionary owns the string.
  virtual std::string_view decode(int32_t code) const = 0;
};

/// The dictionaries a plan is run against, by domain.
using DictionaryMap = llvm::StringMap<std::shared_ptr<Dictionary>>;

} // namespace mlir::meld

#endif // MELD_EXECUTION_DICTIONARY_H
