//===- DictionaryEncode.h - A table's strings as codes ----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_STORE_DICTIONARYENCODE_H
#define MELD_STORE_DICTIONARYENCODE_H

#include "meldstore/FixtureDictionary.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <arrow/status.h>

#include <string>

namespace meldstore {

/// A column of strings, and the domain whose codes it is to become.
struct EncodedColumn {
  std::string name;
  std::string domain;
};

/// Reads the CSV at `path`, replaces each named column's strings with the
/// codes its domain gives them, and writes the result to `out` as Arrow
/// IPC. A string the domain doesn't contain triggers an error.
arrow::Status dictionaryEncode(llvm::StringRef path, llvm::ArrayRef<EncodedColumn> columns,
                               const FixtureStore &store, llvm::StringRef out);

} // namespace meldstore

#endif // MELD_STORE_DICTIONARYENCODE_H
