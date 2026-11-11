//===- DeviceKernels.cpp - What follows a launch, on the card ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "DeviceKernels.h"

#if MELD_ENABLE_CUDA

#include "llvm/ADT/DenseMap.h"

#include <arrow/api.h>
#include <arrow/util/bit_util.h>

#include <cuda.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <utility>

using namespace mlir;
using namespace mlir::meld;

namespace {

#if MELD_ENABLE_DEVICE_RUNTIME
const char kernelsPtx[] =
#include "meld/Execution/DeviceKernelsPtx.inc"
    ;
#endif

/// The block every kernel runs in.
constexpr unsigned blockRows = 256;

arrow::Status check(CUresult result, const char *what) {
  if (result == CUDA_SUCCESS)
    return arrow::Status::OK();
  const char *name = nullptr;
  cuGetErrorName(result, &name);
  return arrow::Status::ExecutionError("could not ", what,
                                       " on the GPU: ", name ? name : "unknown error");
}

CUdeviceptr address(const DataBuffer &buffer) { return reinterpret_cast<CUdeviceptr>(buffer.data); }

/// The kernels' module on each card that has asked for one, by context.
/// Never unloaded: a module goes with its context.
struct LoadedKernels {
  std::mutex mutex;
  llvm::DenseMap<CUcontext, CUmodule> modules;
};

LoadedKernels &loaded() {
  static auto *kernels = new LoadedKernels;
  return *kernels;
}

arrow::Result<CUfunction> kernelNamed(const char *name) {
#if MELD_ENABLE_DEVICE_RUNTIME
  CUcontext context = nullptr;
  ARROW_RETURN_NOT_OK(check(cuCtxGetCurrent(&context), "find the current context"));
  if (!context)
    return arrow::Status::ExecutionError("no GPU context is current");

  CUmodule module = nullptr;
  {
    LoadedKernels &kernels = loaded();
    std::lock_guard<std::mutex> held(kernels.mutex);
    CUmodule &found = kernels.modules[context];
    if (!found)
      ARROW_RETURN_NOT_OK(check(cuModuleLoadData(&found, kernelsPtx), "load Meld's kernels"));
    module = found;
  }
  CUfunction function = nullptr;
  ARROW_RETURN_NOT_OK(check(cuModuleGetFunction(&function, module, name), name));
  return function;
#else
  return arrow::Status::NotImplemented("this build has no kernels of Meld's own for a GPU");
#endif
}

CUstream streamOf(const DeviceWork &work) { return static_cast<CUstream>(work.stream); }

/// Launches `name` over `grid` blocks of `blockRows` lanes.
template <typename... Arguments>
arrow::Status launch(const DeviceWork &work, const char *name, int64_t grid,
                     Arguments... arguments) {
  if (grid <= 0)
    return arrow::Status::OK();
  ARROW_ASSIGN_OR_RAISE(CUfunction function, kernelNamed(name));
  void *pointers[] = {static_cast<void *>(&arguments)...};
  return check(cuLaunchKernel(function, static_cast<unsigned>(grid), 1, 1, blockRows, 1, 1,
                              /*sharedMemBytes=*/0, streamOf(work), pointers, nullptr),
               name);
}

/// Enough blocks of lanes for `rows` rows, the kernels striding over any
/// more.
int64_t gridFor(int64_t rows) {
  return std::clamp<int64_t>((rows + blockRows - 1) / blockRows, 1, 4096);
}

} // namespace

arrow::Result<DataBuffer> mlir::meld::zeroedOnDevice(const DeviceWork &work, int64_t bytes) {
  int64_t padded = (std::max<int64_t>(bytes, 1) + 7) / 8 * 8;
  ARROW_ASSIGN_OR_RAISE(DataBuffer room, allocateOnDevice(*work.allocator, padded, work.stream));
  ARROW_RETURN_NOT_OK(
      check(cuMemsetD8Async(address(room), 0, padded, streamOf(work)), "clear a buffer"));
  room.bytes = bytes;
  return room;
}

arrow::Result<DataBuffer> mlir::meld::shiftBitsOnDevice(const DataBuffer &bits, int64_t offset,
                                                        int64_t rows, const DeviceWork &work) {
  ARROW_ASSIGN_OR_RAISE(DataBuffer shifted,
                        zeroedOnDevice(work, arrow::bit_util::BytesForBits(rows)));
  ARROW_RETURN_NOT_OK(launch(work, "meld_copy_bits", gridFor(rows), address(bits), offset, rows,
                             address(shifted), int64_t{0}));
  ARROW_RETURN_NOT_OK(check(cuStreamSynchronize(streamOf(work)), "shift a bitmap"));
  return shifted;
}

arrow::Result<DataBuffer> mlir::meld::copyToHostMemory(const DataBuffer &device) {
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Buffer> host, arrow::AllocateBuffer(device.bytes));
  if (device.bytes > 0)
    ARROW_RETURN_NOT_OK(check(cuMemcpyDtoH(host->mutable_data(), address(device), device.bytes),
                              "read a column back from"));
  return DataBuffer::host(std::move(host));
}

arrow::Result<DataBuffer> mlir::meld::copyToDeviceMemory(const DataBuffer &host,
                                                         const DeviceWork &work) {
  ARROW_ASSIGN_OR_RAISE(DataBuffer copied,
                        allocateOnDevice(*work.allocator,
                                         arrow::bit_util::RoundUpToMultipleOf64(host.bytes),
                                         work.stream));
  copied.bytes = host.bytes;
  if (host.bytes > 0)
    ARROW_RETURN_NOT_OK(
        check(cuMemcpyHtoDAsync(address(copied), host.data, host.bytes, streamOf(work)),
              "copy a column to"));
  ARROW_RETURN_NOT_OK(check(cuStreamSynchronize(streamOf(work)), "copy a column to"));
  return copied;
}

arrow::Result<CompactedSlots> mlir::meld::compactSlotsOnDevice(const void *claims, int64_t slots,
                                                               ArrayRef<SlotColumn> columns,
                                                               const DeviceWork &work) {
  // As `DeviceKernels.cu` tiles the slots.
  constexpr int64_t claimRounds = 16;
  int64_t tileSlots = blockRows * claimRounds;
  int64_t tiles = (slots + tileSlots - 1) / tileSlots;
  auto claimed = reinterpret_cast<CUdeviceptr>(claims);

  int64_t tileBytes = tiles * static_cast<int64_t>(sizeof(int64_t));
  ARROW_ASSIGN_OR_RAISE(DataBuffer counts,
                        allocateOnDevice(*work.allocator, tileBytes, work.stream));
  ARROW_RETURN_NOT_OK(launch(work, "meld_count_claims", tiles, claimed, slots, address(counts)));

  // A word per tile, which is what makes adding them up here worth less
  // than a kernel to do it.
  std::vector<int64_t> starts(tiles);
  ARROW_RETURN_NOT_OK(
      check(cuMemcpyDtoHAsync(starts.data(), address(counts), tileBytes, streamOf(work)),
            "count a group table's groups"));
  ARROW_RETURN_NOT_OK(check(cuStreamSynchronize(streamOf(work)), "count a group table's groups"));
  CompactedSlots compacted;
  for (int64_t &start : starts)
    compacted.rows += std::exchange(start, compacted.rows);

  ARROW_ASSIGN_OR_RAISE(
      DataBuffer startsOnCard,
      copyToDeviceMemory(DataBuffer{starts.data(), tileBytes, Residence::Host, nullptr}, work));
  ARROW_ASSIGN_OR_RAISE(DataBuffer rows,
                        allocateOnDevice(*work.allocator,
                                         slots * static_cast<int64_t>(sizeof(int64_t)),
                                         work.stream));
  ARROW_RETURN_NOT_OK(launch(work, "meld_place_claims", tiles, claimed, slots,
                             address(startsOnCard), address(rows)));

  // Padded to 64 bytes as Arrow pads buffers, the size a reader may copy a
  // bitmap at.
  int64_t bitmapBytes =
      arrow::bit_util::RoundUpToMultipleOf64(arrow::bit_util::BytesForBits(compacted.rows));
  for (const SlotColumn &column : columns) {
    SlotColumn packed;
    packed.bytes = column.bytes;
    if (column.bytes == 0) {
      ARROW_ASSIGN_OR_RAISE(packed.values, zeroedOnDevice(work, bitmapBytes));
      ARROW_RETURN_NOT_OK(launch(work, "meld_gather_bits", gridFor(slots), address(column.values),
                                 address(rows), slots, address(packed.values)));
    } else {
      ARROW_ASSIGN_OR_RAISE(packed.values, allocateOnDevice(*work.allocator,
                                                            arrow::bit_util::RoundUpToMultipleOf64(
                                                                compacted.rows * column.bytes),
                                                            work.stream));
      ARROW_RETURN_NOT_OK(launch(work, "meld_gather_values", gridFor(slots), address(column.values),
                                 address(rows), slots, address(packed.values), column.bytes));
    }
    if (column.validity.present()) {
      ARROW_ASSIGN_OR_RAISE(packed.validity, zeroedOnDevice(work, bitmapBytes));
      ARROW_RETURN_NOT_OK(launch(work, "meld_gather_bits", gridFor(slots), address(column.validity),
                                 address(rows), slots, address(packed.validity)));
    }
    compacted.columns.push_back(std::move(packed));
  }
  ARROW_RETURN_NOT_OK(check(cuStreamSynchronize(streamOf(work)), "compact a group table"));
  return compacted;
}

arrow::Result<StringsOnDevice>
mlir::meld::gatherStringKeysOnDevice(const SlotColumn &keys, int64_t rows, const DeviceWork &work) {
  int64_t offsetBytes = (rows + 1) * static_cast<int64_t>(sizeof(int32_t));
  ARROW_ASSIGN_OR_RAISE(DataBuffer lengths, zeroedOnDevice(work, offsetBytes));
  ARROW_RETURN_NOT_OK(launch(work, "meld_string_key_lengths", gridFor(rows), address(keys.values),
                             address(keys.validity), rows, address(lengths)));

  // TODO(asuhan): scan on the card once there are groups enough to matter.
  std::vector<int32_t> offsets(rows + 1);
  ARROW_RETURN_NOT_OK(
      check(cuMemcpyDtoHAsync(offsets.data(), address(lengths), offsetBytes, streamOf(work)),
            "measure string keys"));
  ARROW_RETURN_NOT_OK(check(cuStreamSynchronize(streamOf(work)), "measure string keys"));
  int64_t total = 0;
  for (int64_t row = 0; row <= rows; ++row) {
    int64_t length = row < rows ? offsets[row] : 0;
    offsets[row] = static_cast<int32_t>(total);
    total += length;
    if (total > std::numeric_limits<int32_t>::max())
      return arrow::Status::CapacityError("string keys over 2 GiB");
  }

  StringsOnDevice gathered;
  ARROW_ASSIGN_OR_RAISE(
      gathered.offsets,
      copyToDeviceMemory(DataBuffer{offsets.data(), offsetBytes, Residence::Host, nullptr}, work));
  ARROW_ASSIGN_OR_RAISE(
      gathered.chars, allocateOnDevice(*work.allocator, std::max<int64_t>(total, 1), work.stream));
  gathered.chars.bytes = total;
  ARROW_RETURN_NOT_OK(launch(work, "meld_copy_string_keys", gridFor(rows), address(keys.values),
                             address(gathered.offsets), rows, address(gathered.chars)));
  ARROW_RETURN_NOT_OK(check(cuStreamSynchronize(streamOf(work)), "gather string keys"));
  return gathered;
}

#endif // MELD_ENABLE_CUDA
