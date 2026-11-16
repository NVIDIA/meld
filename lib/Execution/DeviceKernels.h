//===- DeviceKernels.h - What follows a launch, on the card -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The host side of `DeviceKernels.cu`: each of these runs on the card
// whose context is current and leaves its result there, in memory from the
// run's allocator, ordered on the run's stream.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_LIB_EXECUTION_DEVICEKERNELS_H
#define MELD_LIB_EXECUTION_DEVICEKERNELS_H

#include "meld/Config.h"

#if MELD_ENABLE_CUDA

#include "meld/Execution/BoundTable.h"
#include "meld/Execution/DeviceAnswer.h"
#include "meld/Runtime/JoinTable.h"

#include "mlir/Support/LLVM.h"

#include <arrow/result.h>

#include <vector>

namespace mlir::meld {

/// Where kernels run from and put what they make.
struct DeviceWork {
  DeviceAllocator *allocator = &defaultDeviceAllocator();
  void *stream = nullptr;
};

/// `bytes` of cleared device memory, padded to a word.
arrow::Result<DataBuffer> zeroedOnDevice(const DeviceWork &work, int64_t bytes);

/// `rows` bits of `bits` from bit `offset`, from bit zero of new memory.
arrow::Result<DataBuffer> shiftBitsOnDevice(const DataBuffer &bits, int64_t offset, int64_t rows,
                                            const DeviceWork &work = {});

/// A device buffer's bytes in this machine's memory. What wrote them has to
/// have finished.
arrow::Result<DataBuffer> copyToHostMemory(const DataBuffer &device);

/// A host buffer's bytes on the card.
arrow::Result<DataBuffer> copyToDeviceMemory(const DataBuffer &host, const DeviceWork &work);

/// One column of a group table's slots: its values, `bytes` to a slot, or
/// a bitmap where that is zero, and its validity where it has one.
struct SlotColumn {
  DataBuffer values;
  DataBuffer validity;
  int32_t bytes = 0;
};

/// The groups of a table on the card, packed to the front of new buffers.
struct CompactedSlots {
  int64_t rows = 0;
  std::vector<SlotColumn> columns;
};

/// The slots of `columns` a group took, as `claims` says with a
/// `MeldSlotClaim` per slot, packed in slot order without leaving the card.
/// What filled the table in has to have finished.
arrow::Result<CompactedSlots> compactSlotsOnDevice(const void *claims, int64_t slots,
                                                   ArrayRef<SlotColumn> columns,
                                                   const DeviceWork &work);

/// A string column on the card, as Arrow lays one out.
struct StringsOnDevice {
  DataBuffer offsets;
  DataBuffer chars;
};

/// The first `rows` `MeldStringKey`s of `keys`, gathered into offsets and
/// bytes without leaving the card.
arrow::Result<StringsOnDevice> gatherStringKeysOnDevice(const SlotColumn &keys, int64_t rows,
                                                        const DeviceWork &work);

/// A join's table on the card: the arrays a `MeldJoinTable` points into,
/// and what they hold.
struct JoinTableOnDevice {
  DataBuffer bucketOffsets;
  DataBuffer rowIds;
  JoinTableLayout layout;
};

/// The table `buildJoinTable` builds over `fragments`, in `buckets`
/// buckets, built on the card. Each fragment's key descriptions are in this
/// machine's memory and the columns they describe on the card.
arrow::Result<JoinTableOnDevice> buildJoinTableOnDevice(ArrayRef<MeldJoinFragment> fragments,
                                                        int32_t keyCount, uint64_t nullSafeKeys,
                                                        int64_t buckets, const DeviceWork &work);

} // namespace mlir::meld

#endif // MELD_ENABLE_CUDA

#endif // MELD_LIB_EXECUTION_DEVICEKERNELS_H
