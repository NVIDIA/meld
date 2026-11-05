//===- DeviceAnswer.h - Device memory and tables on the GPU -----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Memory a run on the GPU takes, from an allocator the caller may supply,
// such as an RMM one, and tables put there for a run to read in place.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_DEVICEANSWER_H
#define MELD_EXECUTION_DEVICEANSWER_H

#include "meld/Config.h"
#include "meld/Execution/BoundTable.h"
#include "meld/Execution/DeviceMemory.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstdint>

namespace mlir::meld {

#if MELD_ENABLE_CUDA

/// `bytes` from `allocator`, given back when the last holder of the buffer
/// lets go of it.
arrow::Result<DataBuffer> allocateOnDevice(DeviceAllocator &allocator, int64_t bytes, void *stream);

/// `table` with every column copied to the first GPU, for a run that reads
/// it there. Encoded columns are copied encoded.
arrow::Result<BoundTable> tableToDevice(const BoundTable &table,
                                        DeviceAllocator &allocator = defaultDeviceAllocator());

/// `table` with every column on the first GPU copied to this machine's
/// memory, such as an answer a run left there.
arrow::Result<BoundTable> tableToHost(const BoundTable &table);

#endif // MELD_ENABLE_CUDA

} // namespace mlir::meld

#endif // MELD_EXECUTION_DEVICEANSWER_H
