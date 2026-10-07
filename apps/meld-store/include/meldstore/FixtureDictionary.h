//===- FixtureDictionary.h - Dictionaries kept in the program ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The strings of a few domains, written here rather than read from
// anywhere.
//
// A dictionary-encoded column is an integer column beside a dictionary, and
// the two are produced together by whatever imported the data. That import
// does not exist yet, so neither do the files it would write, and a fixture
// stands in for them. What a fixture is for is the half of the arrangement
// the import will not change: Meld asks for strings and codes through
// `meld::Dictionary`, and something answers. Only where the answers come
// from is left to settle.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_STORE_FIXTUREDICTIONARY_H
#define MELD_STORE_FIXTUREDICTIONARY_H

#include "meld/Execution/Dictionary.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

#include <arrow/array/array_binary.h>
#include <arrow/result.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace meldstore {

/// Hard-coded dictionary used for testing.
class FixtureDictionary : public mlir::meld::Dictionary {
public:
  /// `values` as the strings of `domain`, in code order: the first of them
  /// is code zero.
  static arrow::Result<std::shared_ptr<FixtureDictionary>>
  of(llvm::StringRef domain, llvm::ArrayRef<llvm::StringRef> values);

  llvm::StringRef domain() const override { return domain_; }

  int64_t size() const override { return values_->length(); }

  int32_t encode(std::string_view value) const override;

  std::string_view decode(int32_t code) const override;

private:
  FixtureDictionary(std::string domain, std::shared_ptr<arrow::StringArray> values,
                    llvm::StringMap<int32_t> codes);

  std::string domain_;

  /// Every string, in code order.
  std::shared_ptr<arrow::StringArray> values_;

  /// String to code mapping.
  llvm::StringMap<int32_t> codes_;
};

/// The dictionaries this storage holds.
class FixtureStore {
public:
  static arrow::Result<FixtureStore> open();

  llvm::ArrayRef<std::shared_ptr<FixtureDictionary>> dictionaries() const { return dictionaries_; }

  /// The dictionary of `domain`, or nothing when this storage has none.
  const FixtureDictionary *find(llvm::StringRef domain) const;

private:
  std::vector<std::shared_ptr<FixtureDictionary>> dictionaries_;
};

} // namespace meldstore

#endif // MELD_STORE_FIXTUREDICTIONARY_H
