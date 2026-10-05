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

#include "meld/Execution/ExecutionUnitABI.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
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

/// One launch as a kernel sees it: the columns of every fragment it covers
/// on the card, room there for the rows a unit may write, and the group
/// table over that room when the unit groups.
///
/// Getting the fragments onto the card is a copy in and reading the answer
/// back a copy out, because Arrow's buffers are the host's. A backend that
/// keeps columns on the GPU between operations is what cuDF is for.
class CudaLaunchExecutor {
public:
  ~CudaLaunchExecutor();
  CudaLaunchExecutor(CudaLaunchExecutor &&) noexcept;
  CudaLaunchExecutor &operator=(CudaLaunchExecutor &&) noexcept;
  CudaLaunchExecutor(const CudaLaunchExecutor &) = delete;
  CudaLaunchExecutor &operator=(const CudaLaunchExecutor &) = delete;

  /// Runs the kernel named `kernel` over these buffers, spread over the
  /// card as `shape` says, and returns the rows it produced.
  ///
  /// A unit that groups leaves each group wherever its keys hashed to and
  /// says nothing about how many it met, so what comes back is squeezed
  /// down to the groups there are: the room made for it was the table's
  /// slots, and the rows returned are fewer.
  arrow::Result<std::shared_ptr<arrow::RecordBatch>> run(StringRef kernel, GpuLaunchShape shape);

private:
  friend class CudaDevice;
  struct State;
  explicit CudaLaunchExecutor(std::unique_ptr<State> state);

  std::unique_ptr<State> state;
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

  /// Makes the kernels in `ptx` available to run. The driver assembles
  /// it for this particular card, and what it assembles is kept: the same
  /// PTX loaded onto that same card again, here or through another
  /// `CudaDevice` of this process, is loaded rather than assembled afresh.
  arrow::Status load(const std::string &ptx);

  /// Copies the columns of every one of `fragments` onto the card and
  /// reserves room there for the `outputCapacity` rows of `outputSchema` a
  /// unit may write, with a group table over that room when the unit
  /// groups — in which case the room is the table's slots rather than rows
  /// of the answer.
  ///
  /// The room is one room and the table one table however many fragments
  /// there are, which is what the fragments going over together is for:
  /// one kernel reads all of them and leaves one answer behind, rather
  /// than a launch and a partial answer apiece.
  ///
  /// What runs over the buffers is `CudaLaunchExecutor::run`. The two are
  /// separate because they are different work: this moves a launch's worth
  /// of memory, and that launches a kernel.
  arrow::Result<CudaLaunchExecutor>
  prepareInputAndOutput(ArrayRef<std::shared_ptr<arrow::RecordBatch>> fragments,
                        const std::shared_ptr<arrow::Schema> &outputSchema, int64_t outputCapacity,
                        GroupShape groups = {});

private:
  friend class CudaLaunchExecutor;
  struct State;
  explicit CudaDevice(std::unique_ptr<State> state);

  std::unique_ptr<State> state;
};

} // namespace mlir::meld

#endif // MELD_ENABLE_CUDA

#endif // MELD_EXECUTION_CUDADEVICE_H
