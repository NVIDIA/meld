//===- DeviceRunner.h - Who runs Meld's own work on a card ------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Meld's own code decides what a run does on a card and in what order:
// load a plan's compiled units, clear the memory a unit writes, run the
// unit, pack a group table's groups, build a join's table, gather string
// keys. A `DeviceRunner` is what carries each of those steps out.
//
// Meld's own runner loads the units as a module and launches a kernel for
// each step. A system that keeps a kernel of its own on the card for as
// long as it serves cannot use that runner, because a kernel launched
// beside one that holds every SM never starts. Such a system sets a runner
// of its own, which carries the same steps out inside its kernel: it calls
// the units as functions, and it calls the functions in
// `meld/Runtime/DeviceFunctions.h` for the rest.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_DEVICERUNNER_H
#define MELD_EXECUTION_DEVICERUNNER_H

#include "meld/Config.h"
#include "meld/Conversion/MeldToExecutionUnit.h"

#include "mlir/Support/LLVM.h"

#include <arrow/result.h>
#include <arrow/status.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace mlir::meld {

#if MELD_ENABLE_CUDA

/// Carries out the steps of a run on a card.
///
/// The methods that take a `stream` are given the `CUstream` the step is
/// ordered on, null for the default one. Such a method may return before
/// its step is done, and `wait` returns once all of them are. A runner may
/// also finish a step before it returns.
class DeviceRunner {
public:
  /// One argument of a unit or of one of Meld's own kernels: `size` bytes
  /// at `bytes`, laid out as the unit, or the kernel in
  /// `DeviceKernels.cu`, takes them.
  struct Argument {
    const void *bytes;
    size_t size;
  };

  virtual ~DeviceRunner() = default;

  /// How a plan's units have to be compiled for this runner. With
  /// `UnitLanes::Grid` a unit is a kernel that the runner launches. With
  /// `UnitLanes::External` a unit is a function that the runner's own
  /// kernel calls, and that kernel says which rows each thread handles.
  virtual UnitLanes unitLanes() const = 0;

  /// Makes the compiled units in `ptx` ready to run on the card whose
  /// context is current. `card` names that card, the same for every run on
  /// it. Returns what `runUnit` is given to name these units. The units
  /// stay ready for as long as what is returned is held.
  virtual arrow::Result<std::shared_ptr<void>> loadUnits(const std::string &ptx,
                                                         StringRef card) = 0;

  /// Runs unit `unit` of `units`, which `loadUnits` returned, and returns
  /// once it has run. `arguments` are the unit's arguments in order.
  /// `gridSize` and `blockSize` are the blocks and the threads of a block
  /// that the run asked for.
  virtual arrow::Status runUnit(void *units, StringRef unit, unsigned gridSize, unsigned blockSize,
                                ArrayRef<Argument> arguments) = 0;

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
