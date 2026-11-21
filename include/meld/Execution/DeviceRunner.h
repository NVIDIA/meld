//===- DeviceRunner.h - Who runs Meld's own work on a card ------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Some of the work Meld does on a card is not part of a compiled plan:
// packing a group table's groups, building a join's table, gathering string
// keys, and clearing memory before it is written. Meld's own code decides
// when that work is needed and in what order. A `DeviceRunner` is what
// carries each piece of it out.
//
// Meld's own runner launches a kernel for each piece. A system that keeps a
// kernel of its own on the card for as long as it serves cannot use that
// runner, because a kernel launched beside one that holds every SM never
// starts. Such a system sets a runner of its own, which carries the same
// work out inside its kernel by calling the functions in
// `meld/Runtime/DeviceFunctions.h`.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_DEVICERUNNER_H
#define MELD_EXECUTION_DEVICERUNNER_H

#include "meld/Config.h"

#include "mlir/Support/LLVM.h"

#include <arrow/status.h>

#include <cstddef>
#include <cstdint>

namespace mlir::meld {

#if MELD_ENABLE_CUDA

/// Carries out the work Meld does on a card outside a compiled plan.
///
/// Every method is given the `CUstream` the work is ordered on, null for
/// the default one. A method may return before its work is done, and
/// `wait` returns once all of it is. A runner may also finish the work
/// before it returns.
class DeviceRunner {
public:
  /// One argument of one of Meld's own kernels: `size` bytes at `bytes`,
  /// laid out as the kernel in `DeviceKernels.cu` takes them.
  struct Argument {
    const void *bytes;
    size_t size;
  };

  virtual ~DeviceRunner() = default;

  /// Does the work of kernel `kernel` of `DeviceKernels.cu` over `rows`
  /// rows. `arguments` are that kernel's arguments in order. Each row has
  /// to be handled once.
  virtual arrow::Status runOverRows(StringRef kernel, int64_t rows, ArrayRef<Argument> arguments,
                                    void *stream) = 0;

  /// Does the work of kernel `kernel` of `DeviceKernels.cu` over `tiles`
  /// tiles of `tileSlots` slots each. A tile is handled by a group of
  /// threads that work together. Meld sizes the arrays it hands these
  /// kernels by `tileSlots`, so a runner has to divide the work into tiles
  /// of exactly that size.
  virtual arrow::Status runOverTiles(StringRef kernel, int64_t tiles, int64_t tileSlots,
                                     ArrayRef<Argument> arguments, void *stream) = 0;

  /// Sets the `bytes` bytes of device memory at `memory` to zero.
  virtual arrow::Status clear(void *memory, int64_t bytes, void *stream) = 0;

  /// Returns once everything ordered on `stream` so far is done, the copies
  /// Meld ordered on it itself included.
  virtual arrow::Status wait(void *stream) = 0;
};

/// Meld's own runner, which launches a kernel for each piece of work.
DeviceRunner &defaultDeviceRunner();

/// The runner in use.
DeviceRunner &deviceRunner();

/// Sets the runner that every run in this process uses from now on. Null
/// sets Meld's own. The runner has to outlive every run that uses it.
void setDeviceRunner(DeviceRunner *runner);

#endif // MELD_ENABLE_CUDA

} // namespace mlir::meld

#endif // MELD_EXECUTION_DEVICERUNNER_H
