//===- CudaDevice.h - Running compiled units on a GPU -----------*- C++ -*-===//
//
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

namespace mlir::meld {
/// Declared in every build, so code that may run on a GPU can take a null
/// one where there is none.
class CudaDevice;
} // namespace mlir::meld

#if MELD_ENABLE_CUDA

#include "meld/Execution/BoundTable.h"
#include "meld/Execution/DeviceMemory.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/GroupTable.h"
#include "meld/Execution/LaunchAnswer.h"
#include "meld/Execution/LruCache.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <memory>
#include <string>

namespace mlir::meld {

class BuildSideTable;
struct Fragment;

/// One launch's rows left on the card, or the code it reported instead.
using DeviceLaunchAnswer = std::variant<BoundTable, LaunchIncomplete>;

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

/// The fragment columns the machine's cards are holding.
///
/// A column a kernel reads has to be on the card, and Arrow's buffers are
/// the host's, so getting it there is a copy over the bus. The copy is
/// worth more than the launch that made it, since the next query to read
/// that column finds it already there, so it is kept; this is the budget
/// and the record of what keeping it comes to.
///
/// A cache per card, because an address is only an address on the card it
/// was reserved on. It outlives any one `CudaDevice`, which lasts a run of
/// a plan where the point of the cache is the run after; what that takes
/// is a context held for as long as the memory is.
class DeviceFragmentCache {
public:
  /// Holds at most `bytes` on each card from here on, dropping what does
  /// not fit. The default is nine tenths of what a card has free when
  /// Meld first opens it: a reservation that finds no room takes it back
  /// from here a column at a time, so the figure is a ceiling on what is
  /// kept and not room denied to a launch.
  static void setBudget(int64_t bytes);

  /// What every card is holding, added up.
  static CacheStatistics statistics();

  /// Lets go of every copy held, on every card. What a launch is reading
  /// lives until the launch is done with it.
  static void clear();
};

/// One launch as a kernel sees it: the columns of every fragment it covers
/// on the card, room there for the rows a unit may write, and the group
/// table over that room when the unit groups.
///
/// A column already on the card is read where it is. One on the host is
/// read from the card's copy, taken from `DeviceFragmentCache` and copied
/// over only where it has not got it.
/// The answer is new, so reading it back is a copy out every time; a
/// caller whose next step is on the card too can leave it there instead.
class CudaLaunchExecutor {
public:
  ~CudaLaunchExecutor();
  CudaLaunchExecutor(CudaLaunchExecutor &&) noexcept;
  CudaLaunchExecutor &operator=(CudaLaunchExecutor &&) noexcept;
  CudaLaunchExecutor(const CudaLaunchExecutor &) = delete;
  CudaLaunchExecutor &operator=(const CudaLaunchExecutor &) = delete;

  /// Runs the kernel named `kernel` over these buffers, spread over the
  /// card as `shape` says, and returns the rows it produced on the host, or
  /// the code it reported instead of them.
  ///
  /// `literals` is the unit's buffer, which goes over with the launch.
  ///
  /// A unit that groups leaves each group wherever its keys hashed to and
  /// says nothing about how many it met, so what comes back is squeezed
  /// down to the groups there are: the room made for it was the table's
  /// slots, and the rows returned are fewer.
  arrow::Result<LaunchAnswer> runForHostResult(StringRef kernel, GpuLaunchShape shape,
                                               ArrayRef<uint8_t> literals);

  /// The same, with the rows kept on the card: the room the launch wrote,
  /// cut to the rows it wrote, or for a unit that groups its groups packed
  /// into new room there. Either is from the device's allocator.
  arrow::Result<DeviceLaunchAnswer> runForDeviceResult(StringRef kernel, GpuLaunchShape shape,
                                                       ArrayRef<uint8_t> literals);

private:
  friend class CudaDevice;
  struct State;
  explicit CudaLaunchExecutor(std::unique_ptr<State> state);

  /// Runs the kernel, which writes its rows into the output buffers on the
  /// card, and answers how many it wrote, or the code it reported instead.
  arrow::Result<std::variant<int64_t, LaunchIncomplete>>
  runKernel(StringRef kernel, GpuLaunchShape shape, ArrayRef<uint8_t> literals);

  std::unique_ptr<State> state;
};

/// One GPU, with Meld's compiled kernels loaded onto it.
class CudaDevice {
public:
  ~CudaDevice();
  CudaDevice(const CudaDevice &) = delete;
  CudaDevice &operator=(const CudaDevice &) = delete;

  /// Opens the GPU the driver numbers `ordinal`, whose launches take their
  /// memory from `allocator`, or from Meld's own where that is null.
  static arrow::Result<std::unique_ptr<CudaDevice>> open(int ordinal = 0,
                                                         DeviceAllocator *allocator = nullptr);

  /// The compute capability, named as the toolchain names it: `sm_80`.
  /// This is what the plan should be compiled for.
  std::string architecture() const;

  /// Makes the kernels in `ptx` available to run. The driver assembles
  /// it for this particular card, and what it assembles is kept: the same
  /// PTX loaded onto that same card again, here or through another
  /// `CudaDevice` of this process, is loaded rather than assembled afresh.
  arrow::Status load(const std::string &ptx);

  /// `table` copied onto this card, a chunk per column, in memory from the
  /// allocator its launches take theirs from.
  arrow::Result<BoundTable> tableOnCard(const arrow::Table &table);

  /// A join's table over `fragments`, as `BuildSideTable::buildOver`
  /// builds one, built on this card where their keys are on it.
  arrow::Result<BuildSideTable> buildJoinTable(ArrayRef<const Fragment *> fragments,
                                               const arrow::Schema &schema,
                                               ArrayRef<unsigned> keyColumns,
                                               uint64_t nullSafeKeys);

  /// Copies the columns of every one of `fragments` onto the card, where
  /// they are not there already, and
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
  /// What runs over the buffers is `CudaLaunchExecutor::runForHostResult`. The two are
  /// separate because they are different work: this moves a launch's worth
  /// of memory, and that launches a kernel.
  arrow::Result<CudaLaunchExecutor>
  prepareInputAndOutput(ArrayRef<const Fragment *> fragments, ArrayRef<int64_t> fragmentCounts,
                        const std::shared_ptr<arrow::Schema> &outputSchema, int64_t outputCapacity,
                        GroupShape groups = {},
                        ArrayRef<std::shared_ptr<arrow::Field>> keyFields = {},
                        ArrayRef<const BuildSideTable *> joins = {});

private:
  friend class CudaLaunchExecutor;
  struct State;
  explicit CudaDevice(std::unique_ptr<State> state);

  std::unique_ptr<State> state;
};

} // namespace mlir::meld

#endif // MELD_ENABLE_CUDA

#endif // MELD_EXECUTION_CUDADEVICE_H
