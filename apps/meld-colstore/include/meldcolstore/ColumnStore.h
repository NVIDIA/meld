//===- ColumnStore.h - Tables kept on disk as Meld binds them ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// A table in a directory: a file of buffers per column, each buffer on a
// 64-byte boundary, and `manifest.json` saying what the buffers are. A
// column may be stored encoded by a `codec.scheme`, as Meld's encoder lays
// it out, and is read back encoded: the scheme's channels are what Meld
// reads, so nothing is decoded on the way in.
//
//===----------------------------------------------------------------------===//

#ifndef MELDCOLSTORE_COLUMNSTORE_H
#define MELDCOLSTORE_COLUMNSTORE_H

#include "meld/Dialect/Codec/IR/CodecOps.h"
#include "meld/Execution/BoundTable.h"

#include "mlir/IR/MLIRContext.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <string>
#include <vector>

namespace meldcolstore {

/// A column to store encoded, and the scheme to encode it by.
struct ColumnScheme {
  std::string column;
  mlir::meld::codec::SchemeOp scheme;
};

/// Writes `table` to `directory` as the table `name`, encoding the columns
/// `schemes` names. The directory is made if it is not there, and what was
/// in it is replaced.
arrow::Status writeStore(const std::string &directory, const std::string &name,
                         const arrow::Table &table, const std::vector<ColumnScheme> &schemes);

/// A table read back from a store.
struct StoredTable {
  std::string name;
  mlir::meld::BoundTable table;
};

/// Reads the table in `directory`. Its buffers are the files mapped into
/// memory, which stay mapped for as long as anything holds a column. The
/// schemes of encoded columns are parsed in `context`, which has to have
/// the codec dialect loaded.
arrow::Result<StoredTable> readStore(const std::string &directory, mlir::MLIRContext &context);

} // namespace meldcolstore

#endif // MELDCOLSTORE_COLUMNSTORE_H
