//===- CudaDevice.h - Running compiled units on a GPU -----------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The GPU as the runtime sees it: somewhere to put Arrow buffers, and
// somewhere to run the PTX the compiler produced over them.
//
// This is the driver API and nothing above it. Meld compiles the kernel
// itself and the driver assembles the PTX, so there is no nvcc to run at
// build time and no CUDA runtime to link.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_CUDADEVICE_H
#define MELD_EXECUTION_CUDADEVICE_H

#include "meld/Config.h"

#if MELD_ENABLE_CUDA

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <memory>
#include <string>

namespace mlir::meld {

/// How a kernel is spread over the GPU. Zero for either is a request to
/// choose one from the rows there are to get through.
struct GpuLaunchShape {
  unsigned blockSize = 0;
  unsigned gridSize = 0;

  /// The shape this becomes for `rows` rows: enough lanes to cover them,
  /// within what a launch may ask for.
  GpuLaunchShape resolve(int64_t rows) const;

  /// How many lanes the launch has, which is the most rows of running
  /// totals an aggregating unit can leave behind.
  int64_t lanes() const { return static_cast<int64_t>(blockSize) * gridSize; }
};

/// How a unit that groups reads its output buffers: the first
/// `keyColumns` of them hold a group's keys and the rest its measures,
/// and a row is a slot of a hash table rather than the next row. No keys
/// is a unit that does not group, and reads its buffers as rows.
struct GroupShape {
  int32_t keyColumns = 0;

  bool groups() const { return keyColumns != 0; }
};

/// One GPU, with Meld's compiled kernels loaded onto it.
class CudaDevice {
public:
  ~CudaDevice();
  CudaDevice(const CudaDevice &) = delete;
  CudaDevice &operator=(const CudaDevice &) = delete;

  /// Opens the machine's first GPU.
  static arrow::Result<std::unique_ptr<CudaDevice>> open();

  /// The compute capability, named as the toolchain names it: `sm_80`.
  /// This is what the plan should be compiled for.
  std::string architecture() const;

  /// Makes the kernels in `ptx` available to `run`. The driver assembles
  /// it for this particular card, and what it assembles is kept: the same
  /// PTX loaded onto that same card again, here or through another
  /// `CudaDevice` of this process, is loaded rather than assembled afresh.
  arrow::Status load(const std::string &ptx);

  /// Runs the kernel named `kernel` over `chunk` and returns the rows it
  /// produced, at most `outputCapacity` of them.
  ///
  /// The chunk's buffers go to the GPU and the results come back: this is
  /// a copy in and a copy out, because Arrow's buffers are the host's. A
  /// backend that keeps columns on the GPU between operations is what cuDF
  /// is for.
  ///
  /// A unit that groups is given a group table over its output buffers,
  /// and what comes back of it is squeezed down to the groups there are:
  /// `outputCapacity` is the table's slots then, and the rows returned are
  /// fewer.
  arrow::Result<std::shared_ptr<arrow::RecordBatch>>
  run(StringRef kernel, const arrow::RecordBatch &chunk,
      const std::shared_ptr<arrow::Schema> &outputSchema, int64_t outputCapacity,
      GpuLaunchShape shape, GroupShape groups = {});

private:
  struct State;
  explicit CudaDevice(std::unique_ptr<State> state);

  std::unique_ptr<State> state;
};

} // namespace mlir::meld

#endif // MELD_ENABLE_CUDA

#endif // MELD_EXECUTION_CUDADEVICE_H
