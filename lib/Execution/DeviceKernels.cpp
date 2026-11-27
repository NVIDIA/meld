//===- DeviceKernels.cpp - What follows a launch, on the card ---*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "DeviceKernels.h"

#include "meld/Execution/DeviceRunner.h"

#if MELD_ENABLE_CUDA

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>
#include <arrow/util/bit_util.h>

#include <cuda.h>

#include <algorithm>
#include <atomic>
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

/// The rounds of a block a tile of slots or buckets is, as
/// `DeviceKernels.cu` tiles them.
constexpr int64_t claimRounds = 16;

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
    if (!found) {
      ARROW_ASSIGN_OR_RAISE(std::string image,
                            assembleForCurrentCard({{kernelsPtx, "assemble Meld's kernels"}}));
      ARROW_RETURN_NOT_OK(check(cuModuleLoadData(&found, image.data()), "load Meld's kernels"));
    }
    module = found;
  }
  CUfunction function = nullptr;
  ARROW_RETURN_NOT_OK(check(cuModuleGetFunction(&function, module, name), name));
  return function;
#else
  return arrow::Status::NotImplemented("this build has no kernels of Meld's own for a GPU");
#endif
}

/// Enough blocks of lanes for `rows` rows, the kernels striding over any
/// more.
int64_t gridFor(int64_t rows) {
  return std::clamp<int64_t>((rows + blockRows - 1) / blockRows, 1, 4096);
}

/// Meld's own runner, which launches each kernel in blocks of `blockRows`
/// lanes.
class KernelRunner final : public DeviceRunner {
public:
  UnitLanes unitLanes() const override { return UnitLanes::Grid; }

  arrow::Result<std::shared_ptr<void>> loadUnits(const std::string &ptx, StringRef card) override {
    return loadUnitsAsModule(ptx, card);
  }

  arrow::Status runUnit(void *units, StringRef unit, unsigned gridSize, unsigned blockSize,
                        ArrayRef<Argument> arguments) override {
    return launchUnit(units, unit, gridSize, blockSize, arguments);
  }

  arrow::Status runOverRows(StringRef kernel, int64_t rows, ArrayRef<Argument> arguments,
                            void *stream) override {
    return launch(kernel, gridFor(rows), arguments, stream);
  }

  /// One block per tile, which the kernels go over in `claimRounds` rounds.
  arrow::Status runOverTiles(StringRef kernel, int64_t tiles, int64_t tileSlots,
                             ArrayRef<Argument> arguments, void *stream) override {
    if (tileSlots != blockRows * claimRounds)
      return arrow::Status::Invalid("Meld's kernels take tiles of ", blockRows * claimRounds,
                                    " slots, not ", tileSlots);
    return launch(kernel, tiles, arguments, stream);
  }

  arrow::Status clear(void *memory, int64_t bytes, void *stream) override {
    return check(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(memory), 0, bytes,
                                 static_cast<CUstream>(stream)),
                 "clear a buffer");
  }

  arrow::Status wait(void *stream) override {
    return check(cuStreamSynchronize(static_cast<CUstream>(stream)), "finish work");
  }

private:
  arrow::Status launch(StringRef kernel, int64_t grid, ArrayRef<Argument> arguments, void *stream) {
    if (grid <= 0)
      return arrow::Status::OK();
    std::string name = kernel.str();
    ARROW_ASSIGN_OR_RAISE(CUfunction function, kernelNamed(name.c_str()));
    SmallVector<void *, 8> pointers;
    for (const Argument &argument : arguments)
      pointers.push_back(const_cast<void *>(argument.bytes));
    return check(cuLaunchKernel(function, static_cast<unsigned>(grid), 1, 1, blockRows, 1, 1,
                                /*sharedMemBytes=*/0, static_cast<CUstream>(stream),
                                pointers.data(), nullptr),
                 name.c_str());
  }
};

std::atomic<DeviceRunner *> &runnerInUse() {
  static std::atomic<DeviceRunner *> runner{nullptr};
  return runner;
}

/// Hands kernel `kernel` and its arguments to the runner in use, to run
/// over `rows` rows.
template <typename... Arguments>
arrow::Status runOverRows(const DeviceWork &work, const char *kernel, int64_t rows,
                          Arguments... arguments) {
  DeviceRunner::Argument described[] = {{&arguments, sizeof(arguments)}...};
  return deviceRunner().runOverRows(kernel, rows, described, work.stream);
}

/// Hands kernel `kernel` and its arguments to the runner in use, to run
/// over `tiles` tiles of `tileSlots` slots.
template <typename... Arguments>
arrow::Status runOverTiles(const DeviceWork &work, const char *kernel, int64_t tiles,
                           int64_t tileSlots, Arguments... arguments) {
  DeviceRunner::Argument described[] = {{&arguments, sizeof(arguments)}...};
  return deviceRunner().runOverTiles(kernel, tiles, tileSlots, described, work.stream);
}

} // namespace

DeviceRunner &mlir::meld::defaultDeviceRunner() {
  static auto *runner = new KernelRunner;
  return *runner;
}

DeviceRunner &mlir::meld::deviceRunner() {
  DeviceRunner *runner = runnerInUse().load();
  return runner ? *runner : defaultDeviceRunner();
}

void mlir::meld::setDeviceRunner(DeviceRunner *runner) { runnerInUse().store(runner); }

arrow::Result<DataBuffer> mlir::meld::zeroedOnDevice(const DeviceWork &work, int64_t bytes) {
  int64_t padded = (std::max<int64_t>(bytes, 1) + 7) / 8 * 8;
  ARROW_ASSIGN_OR_RAISE(DataBuffer room, allocateOnDevice(*work.allocator, padded, work.stream));
  ARROW_RETURN_NOT_OK(deviceRunner().clear(const_cast<void *>(room.data), padded, work.stream));
  room.bytes = bytes;
  return room;
}

arrow::Result<DataBuffer> mlir::meld::shiftBitsOnDevice(const DataBuffer &bits, int64_t offset,
                                                        int64_t rows, const DeviceWork &work) {
  ARROW_ASSIGN_OR_RAISE(DataBuffer shifted,
                        zeroedOnDevice(work, arrow::bit_util::BytesForBits(rows)));
  ARROW_RETURN_NOT_OK(runOverRows(work, "meld_copy_bits", rows, address(bits), offset, rows,
                                  address(shifted), int64_t{0}));
  ARROW_RETURN_NOT_OK(deviceRunner().wait(work.stream));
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
    ARROW_RETURN_NOT_OK(check(cuMemcpyHtoDAsync(address(copied), host.data, host.bytes,
                                                static_cast<CUstream>(work.stream)),
                              "copy a column to"));
  ARROW_RETURN_NOT_OK(deviceRunner().wait(work.stream));
  return copied;
}

arrow::Result<CompactedSlots> mlir::meld::compactSlotsOnDevice(const void *claims, int64_t slots,
                                                               ArrayRef<SlotColumn> columns,
                                                               const DeviceWork &work) {
  int64_t tileSlots = blockRows * claimRounds;
  int64_t tiles = (slots + tileSlots - 1) / tileSlots;
  auto claimed = reinterpret_cast<CUdeviceptr>(claims);

  int64_t tileBytes = tiles * static_cast<int64_t>(sizeof(int64_t));
  ARROW_ASSIGN_OR_RAISE(DataBuffer counts,
                        allocateOnDevice(*work.allocator, tileBytes, work.stream));
  ARROW_RETURN_NOT_OK(
      runOverTiles(work, "meld_count_claims", tiles, tileSlots, claimed, slots, address(counts)));

  // A word per tile, which is what makes adding them up here worth less
  // than a kernel to do it.
  std::vector<int64_t> starts(tiles);
  ARROW_RETURN_NOT_OK(check(cuMemcpyDtoHAsync(starts.data(), address(counts), tileBytes,
                                              static_cast<CUstream>(work.stream)),
                            "count a group table's groups"));
  ARROW_RETURN_NOT_OK(deviceRunner().wait(work.stream));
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
  ARROW_RETURN_NOT_OK(runOverTiles(work, "meld_place_claims", tiles, tileSlots, claimed, slots,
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
      ARROW_RETURN_NOT_OK(runOverRows(work, "meld_gather_bits", slots, address(column.values),
                                      address(rows), slots, address(packed.values)));
    } else {
      ARROW_ASSIGN_OR_RAISE(packed.values, allocateOnDevice(*work.allocator,
                                                            arrow::bit_util::RoundUpToMultipleOf64(
                                                                compacted.rows * column.bytes),
                                                            work.stream));
      ARROW_RETURN_NOT_OK(runOverRows(work, "meld_gather_values", slots, address(column.values),
                                      address(rows), slots, address(packed.values), column.bytes));
    }
    if (column.validity.present()) {
      ARROW_ASSIGN_OR_RAISE(packed.validity, zeroedOnDevice(work, bitmapBytes));
      ARROW_RETURN_NOT_OK(runOverRows(work, "meld_gather_bits", slots, address(column.validity),
                                      address(rows), slots, address(packed.validity)));
    }
    compacted.columns.push_back(std::move(packed));
  }
  ARROW_RETURN_NOT_OK(deviceRunner().wait(work.stream));
  return compacted;
}

arrow::Result<StringsOnDevice>
mlir::meld::gatherStringKeysOnDevice(const SlotColumn &keys, int64_t rows, const DeviceWork &work) {
  int64_t offsetBytes = (rows + 1) * static_cast<int64_t>(sizeof(int32_t));
  ARROW_ASSIGN_OR_RAISE(DataBuffer lengths, zeroedOnDevice(work, offsetBytes));
  ARROW_RETURN_NOT_OK(runOverRows(work, "meld_string_key_lengths", rows, address(keys.values),
                                  address(keys.validity), rows, address(lengths)));

  // TODO(asuhan): scan on the card once there are groups enough to matter.
  std::vector<int32_t> offsets(rows + 1);
  ARROW_RETURN_NOT_OK(check(cuMemcpyDtoHAsync(offsets.data(), address(lengths), offsetBytes,
                                              static_cast<CUstream>(work.stream)),
                            "measure string keys"));
  ARROW_RETURN_NOT_OK(deviceRunner().wait(work.stream));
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
  ARROW_RETURN_NOT_OK(runOverRows(work, "meld_copy_string_keys", rows, address(keys.values),
                                  address(gathered.offsets), rows, address(gathered.chars)));
  ARROW_RETURN_NOT_OK(deviceRunner().wait(work.stream));
  return gathered;
}

arrow::Result<JoinTableOnDevice>
mlir::meld::buildJoinTableOnDevice(ArrayRef<MeldJoinFragment> fragments, int32_t keyCount,
                                   uint64_t nullSafeKeys, int64_t buckets, const DeviceWork &work) {
  // Each fragment's key descriptions, copied over for its kernels to read.
  int64_t keyBytes = keyCount * static_cast<int64_t>(sizeof(MeldColumn));
  std::vector<DataBuffer> keys;
  std::vector<MeldJoinFragment> onCard;
  for (const MeldJoinFragment &fragment : fragments) {
    ARROW_ASSIGN_OR_RAISE(
        DataBuffer copied,
        copyToDeviceMemory(DataBuffer{fragment.keys, keyBytes, Residence::Host, nullptr}, work));
    onCard.push_back(MeldJoinFragment{static_cast<const MeldColumn *>(copied.data), fragment.rows});
    keys.push_back(std::move(copied));
  }

  int64_t bucketBytes = buckets * static_cast<int64_t>(sizeof(int64_t));
  ARROW_ASSIGN_OR_RAISE(DataBuffer counts, zeroedOnDevice(work, bucketBytes));
  for (const MeldJoinFragment &fragment : onCard)
    ARROW_RETURN_NOT_OK(runOverRows(work, "meld_count_join_rows", fragment.rows, fragment, keyCount,
                                    nullSafeKeys, buckets, address(counts)));

  int64_t tileBuckets = blockRows * claimRounds;
  int64_t tiles = (buckets + tileBuckets - 1) / tileBuckets;
  int64_t sumBytes = 3 * tiles * static_cast<int64_t>(sizeof(int64_t));
  ARROW_ASSIGN_OR_RAISE(DataBuffer sums, allocateOnDevice(*work.allocator, sumBytes, work.stream));
  ARROW_RETURN_NOT_OK(runOverTiles(work, "meld_sum_join_buckets", tiles, tileBuckets,
                                   address(counts), buckets, address(sums)));

  // Three words per tile, few enough to add up here.
  std::vector<int64_t> tileSums(3 * tiles);
  ARROW_RETURN_NOT_OK(check(cuMemcpyDtoHAsync(tileSums.data(), address(sums), sumBytes,
                                              static_cast<CUstream>(work.stream)),
                            "count a join's buckets"));
  ARROW_RETURN_NOT_OK(deviceRunner().wait(work.stream));
  JoinTableOnDevice built;
  std::vector<int64_t> starts(tiles);
  for (int64_t tile = 0; tile < tiles; ++tile) {
    starts[tile] = built.layout.rows;
    built.layout.rows += tileSums[3 * tile];
    built.layout.mostInABucket = std::max(built.layout.mostInABucket, tileSums[3 * tile + 1]);
    built.layout.filledBuckets += tileSums[3 * tile + 2];
  }

  int64_t tileBytes = tiles * static_cast<int64_t>(sizeof(int64_t));
  ARROW_ASSIGN_OR_RAISE(
      DataBuffer startsOnCard,
      copyToDeviceMemory(DataBuffer{starts.data(), tileBytes, Residence::Host, nullptr}, work));
  ARROW_ASSIGN_OR_RAISE(
      built.bucketOffsets,
      allocateOnDevice(*work.allocator, bucketBytes + sizeof(int64_t), work.stream));
  ARROW_RETURN_NOT_OK(runOverTiles(work, "meld_place_join_buckets", tiles, tileBuckets,
                                   address(counts), buckets, address(startsOnCard),
                                   address(built.bucketOffsets)));

  // One id even for an empty build side, so that the table points at
  // memory.
  ARROW_ASSIGN_OR_RAISE(built.rowIds,
                        allocateOnDevice(*work.allocator,
                                         std::max<int64_t>(built.layout.rows, 1) * sizeof(int64_t),
                                         work.stream));
  for (auto [index, fragment] : llvm::enumerate(onCard))
    ARROW_RETURN_NOT_OK(runOverRows(work, "meld_scatter_join_rows", fragment.rows, fragment,
                                    static_cast<int64_t>(index), keyCount, nullSafeKeys, buckets,
                                    address(counts), address(built.rowIds)));
  ARROW_RETURN_NOT_OK(deviceRunner().wait(work.stream));
  return built;
}

#endif // MELD_ENABLE_CUDA
