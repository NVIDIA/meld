//===- meld-store.cpp - Meld's dictionary storage --------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Says what the storage holds, asks a dictionary for a string's code or a
// code's string, and writes a table with its strings stored as codes.
//
//===----------------------------------------------------------------------===//

#include "meldstore/DictionaryEncode.h"
#include "meldstore/FixtureDictionary.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/result.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>

using llvm::StringRef;
using meldstore::FixtureDictionary;
using meldstore::FixtureStore;

namespace cl = llvm::cl;

namespace {

StringRef asStringRef(std::string_view text) { return StringRef(text.data(), text.size()); }

cl::opt<bool> list("list", cl::desc("Name every domain the storage holds"));

cl::opt<std::string> dumpDomain("dump", cl::desc("Print a domain's strings, by code"),
                                cl::value_desc("domain"));

cl::opt<std::string> encodeBinding("encode",
                                   cl::desc("Print the code a domain gives a string, "
                                            "as <domain>=<string>"),
                                   cl::value_desc("domain=string"));

cl::opt<std::string> decodeBinding("decode",
                                   cl::desc("Print the string a domain's code stands for, "
                                            "as <domain>=<code>"),
                                   cl::value_desc("domain=code"));

cl::opt<std::string> dictionaryEncodePath("dictionary-encode",
                                          cl::desc("Read this CSV and write it with the columns "
                                                   "named by --column stored as codes"),
                                          cl::value_desc("path"));

cl::list<std::string> encodedColumns("column",
                                     cl::desc("A column of the table to encode, and the "
                                              "domain to encode it against, as "
                                              "<column>=<domain>"),
                                     cl::value_desc("column=domain"));

cl::opt<std::string> outputPath("o", cl::desc("Write the encoded table here, as Arrow IPC"),
                                cl::value_desc("path"));

/// The dictionary of `domain`, reporting when there is none.
const FixtureDictionary *dictionaryOf(const FixtureStore &store, StringRef domain) {
  const FixtureDictionary *dictionary = store.find(domain);
  if (!dictionary)
    llvm::errs() << "meld-store: the storage holds no domain '" << domain << "'\n";
  return dictionary;
}

/// Splits `<domain>=<rest>`, reporting when it does not.
bool splitBinding(StringRef option, StringRef binding, StringRef &domain, StringRef &rest) {
  std::tie(domain, rest) = binding.split('=');
  if (domain.empty() || rest.empty()) {
    llvm::errs() << "meld-store: expected --" << option << " <domain>=<value>, got '" << binding
                 << "'\n";
    return false;
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "Meld's dictionary storage\n");

  const unsigned asked = list + !dumpDomain.empty() + !encodeBinding.empty() +
                         !decodeBinding.empty() + !dictionaryEncodePath.empty();
  if (asked != 1) {
    llvm::errs() << "meld-store: pass exactly one of --list, --dump, --encode, --decode, "
                    "--dictionary-encode\n";
    return 1;
  }

  arrow::Result<FixtureStore> store = FixtureStore::open();
  if (!store.ok()) {
    llvm::errs() << "meld-store: could not open the storage: " << store.status().message() << "\n";
    return 1;
  }

  if (list) {
    for (const std::shared_ptr<FixtureDictionary> &dictionary : store->dictionaries())
      llvm::outs() << dictionary->domain() << ": " << dictionary->size() << " strings\n";
    return 0;
  }

  if (!dumpDomain.empty()) {
    const FixtureDictionary *dictionary = dictionaryOf(*store, dumpDomain);
    if (!dictionary)
      return 1;
    for (int32_t code = 0; code < dictionary->size(); ++code)
      llvm::outs() << code << "\t" << asStringRef(dictionary->decode(code)) << "\n";
    return 0;
  }

  if (!dictionaryEncodePath.empty()) {
    if (outputPath.empty()) {
      llvm::errs() << "meld-store: pass -o <path> to say where the encoded table goes\n";
      return 1;
    }

    llvm::SmallVector<meldstore::EncodedColumn> columns;
    for (StringRef binding : encodedColumns) {
      StringRef name, domain;
      std::tie(name, domain) = binding.split('=');
      if (name.empty() || domain.empty()) {
        llvm::errs() << "meld-store: expected --column <column>=<domain>, got '" << binding
                     << "'\n";
        return 1;
      }
      columns.push_back({name.str(), domain.str()});
    }
    if (columns.empty()) {
      llvm::errs() << "meld-store: pass --column <column>=<domain> to say what to encode\n";
      return 1;
    }

    if (arrow::Status status = dictionaryEncode(dictionaryEncodePath, columns, *store, outputPath);
        !status.ok()) {
      llvm::errs() << "meld-store: could not encode " << dictionaryEncodePath << ": "
                   << status.message() << "\n";
      return 1;
    }
    return 0;
  }

  if (!encodeBinding.empty()) {
    StringRef domain, value;
    if (!splitBinding("encode", encodeBinding, domain, value))
      return 1;
    const FixtureDictionary *dictionary = dictionaryOf(*store, domain);
    if (!dictionary)
      return 1;

    llvm::outs() << dictionary->encode(std::string_view(value.data(), value.size())) << "\n";
    return 0;
  }

  StringRef domain, text;
  if (!splitBinding("decode", decodeBinding, domain, text))
    return 1;
  const FixtureDictionary *dictionary = dictionaryOf(*store, domain);
  if (!dictionary)
    return 1;

  int32_t code = 0;
  if (text.getAsInteger(10, code)) {
    llvm::errs() << "meld-store: '" << text << "' is not a code\n";
    return 1;
  }
  if (code < 0 || code >= dictionary->size()) {
    llvm::errs() << "meld-store: the domain '" << domain << "' has no code " << code << "\n";
    return 1;
  }

  llvm::outs() << asStringRef(dictionary->decode(code)) << "\n";
  return 0;
}
