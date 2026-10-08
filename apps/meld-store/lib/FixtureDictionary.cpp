//===- FixtureDictionary.cpp - Dictionaries kept in the program -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meldstore/FixtureDictionary.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"

#include <arrow/array/builder_binary.h>
#include <arrow/status.h>

#include <iterator>
#include <utility>

using llvm::ArrayRef;
using llvm::StringMap;
using llvm::StringRef;

namespace meldstore {

FixtureDictionary::FixtureDictionary(std::string domain, std::shared_ptr<arrow::StringArray> values,
                                     StringMap<int32_t> codes)
    : domain_(std::move(domain)), values_(std::move(values)), codes_(std::move(codes)) {}

arrow::Result<std::shared_ptr<FixtureDictionary>>
FixtureDictionary::of(StringRef domain, ArrayRef<StringRef> values) {
  arrow::StringBuilder builder;
  ARROW_RETURN_NOT_OK(builder.Reserve(values.size()));

  StringMap<int32_t> codes;
  for (auto [code, value] : llvm::enumerate(values)) {
    if (!codes.try_emplace(value, static_cast<int32_t>(code)).second)
      return arrow::Status::Invalid("the dictionary of '", domain.str(), "' holds '", value.str(),
                                    "' twice");
    ARROW_RETURN_NOT_OK(builder.Append(value.data(), static_cast<int32_t>(value.size())));
  }

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Array> built, builder.Finish());
  auto strings = std::static_pointer_cast<arrow::StringArray>(built);

  return std::shared_ptr<FixtureDictionary>(
      new FixtureDictionary(domain.str(), std::move(strings), std::move(codes)));
}

int32_t FixtureDictionary::encode(std::string_view value) const {
  const auto code = codes_.find(StringRef(value.data(), value.size()));
  if (code == codes_.end())
    return mlir::meld::notInDictionary;
  return code->second;
}

std::string_view FixtureDictionary::decode(int32_t code) const {
  if (code < 0 || code >= size())
    llvm::report_fatal_error(llvm::Twine("the dictionary of '") + domain_ + "' has no code " +
                                 llvm::Twine(code),
                             /*GenCrashDiag=*/false);
  return values_->GetView(code);
}

namespace {

const StringRef returnFlags[] = {"A", "N", "R"};
const StringRef lineStatuses[] = {"F", "O"};
const StringRef nations[] = {"ALGERIA", "ARGENTINA", "BRAZIL", "CANADA", "EGYPT"};

struct Fixture {
  StringRef domain;
  ArrayRef<StringRef> values;
};

const Fixture fixtures[] = {
    {"returnflag", returnFlags},
    {"linestatus", lineStatuses},
    {"nation", nations},
};

} // namespace

arrow::Result<FixtureStore> FixtureStore::open() {
  FixtureStore store;
  store.dictionaries_.reserve(std::size(fixtures));
  for (const Fixture &fixture : fixtures) {
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<FixtureDictionary> dictionary,
                          FixtureDictionary::of(fixture.domain, fixture.values));
    store.dictionaries_.push_back(std::move(dictionary));
  }
  return store;
}

const FixtureDictionary *FixtureStore::find(StringRef domain) const {
  for (const std::shared_ptr<FixtureDictionary> &dictionary : dictionaries_)
    if (dictionary->domain() == domain)
      return dictionary.get();
  return nullptr;
}

} // namespace meldstore
