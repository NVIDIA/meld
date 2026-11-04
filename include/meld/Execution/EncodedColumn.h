//===- EncodedColumn.h - Columns encoded by a codec.scheme ------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// A column encoded by a `codec.scheme`, bound to a plan as a `BoundColumn`
// whose chunks hold the scheme's channel buffers. Either made from buffers
// encoded elsewhere, on the host or on the GPU, or encoded here.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_ENCODEDCOLUMN_H
#define MELD_EXECUTION_ENCODEDCOLUMN_H

#include "meld/Execution/BoundTable.h"

#include "mlir/Support/LLVM.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace mlir::meld {

namespace codec {
class SchemeOp;
} // namespace codec

/// A column of `rows` rows of `field`'s type, encoded elsewhere by `scheme`,
/// in one chunk. The scheme's type is the field's, a narrower one for a
/// signed integer or a type stored as one, or for a float the integer of its
/// width (`codec::decodesTo`). `channels` are in `codec::channelBuffersOf`
/// order, laid out
/// as Meld's encoder lays them out, and each must hold what the rows need
/// of it; words and compact data are read through their offsets, which are
/// not checked. `validity` is absent when no row is NULL, and a device one
/// comes with `nullCount`.
arrow::Result<BoundColumn> makeEncodedColumn(codec::SchemeOp scheme,
                                             std::shared_ptr<arrow::Field> field, int64_t rows,
                                             std::vector<DataBuffer> channels,
                                             DataBuffer validity = {}, int64_t nullCount = -1);

/// `column`, a plain column in this machine's memory, encoded by `scheme`
/// chunk by chunk of it. Each of its chunks starts a scheme chunk. A scheme
/// narrower than the column fails on a value it cannot store.
arrow::Result<BoundColumn> encodeColumn(const BoundColumn &column, codec::SchemeOp scheme);

} // namespace mlir::meld

#endif // MELD_EXECUTION_ENCODEDCOLUMN_H
