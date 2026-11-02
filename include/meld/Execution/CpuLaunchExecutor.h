//===- CpuLaunchExecutor.h - Running compiled units on a CPU ----*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// This machine as the runtime sees it: somewhere to put the buffers a
// compiled unit reads and writes, and somewhere to call it over them.
//
// There is no memory to reach across here and no kernel to launch, so the
// buffers are Arrow's own and running a unit is calling a function
// pointer. What is left is laying out what the unit is handed, which is
// the same work on either kind of machine: `CudaLaunchExecutor` is this
// file's counterpart for a card.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_CPULAUNCHEXECUTOR_H
#define MELD_EXECUTION_CPULAUNCHEXECUTOR_H

#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/FragmentCache.h"
#include "meld/Execution/GroupTable.h"
#include "meld/Execution/LaunchAnswer.h"
#include "meld/Runtime/JoinTable.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <memory>

namespace mlir::meld {

/// One launch as a unit on this machine sees it: the columns of every
/// fragment the launch covers, room for the rows the unit may write, and
/// the group table over that room when the unit groups.
class CpuLaunchExecutor {
public:
  ~CpuLaunchExecutor();
  CpuLaunchExecutor(CpuLaunchExecutor &&) noexcept;
  CpuLaunchExecutor &operator=(CpuLaunchExecutor &&) noexcept;
  CpuLaunchExecutor(const CpuLaunchExecutor &) = delete;
  CpuLaunchExecutor &operator=(const CpuLaunchExecutor &) = delete;

  /// The columns of each of `fragments` as a unit reads them and room for
  /// the `outputCapacity` rows of `outputSchema` it may write, with a
  /// group table over that room when the unit groups — in which case the
  /// room is the table's slots rather than rows of the answer.
  ///
  /// The room is one room and the table one table, however many fragments
  /// there are: a unit reads them one after another and writes what it
  /// makes of all of them in the same place, which is the whole of why
  /// they are handed over together.
  ///
  /// Nothing is copied: a unit reads the fragments' own buffers, which
  /// have to be in this machine's memory.
  static arrow::Result<CpuLaunchExecutor>
  prepareInputAndOutput(ArrayRef<const Fragment *> fragments, ArrayRef<int64_t> fragmentCounts,
                        const std::shared_ptr<arrow::Schema> &outputSchema, int64_t outputCapacity,
                        GroupShape groups = {},
                        ArrayRef<std::shared_ptr<arrow::Field>> keyFields = {},
                        ArrayRef<const MeldJoinTable *> joins = {});

  /// Runs `code` over these buffers and returns the rows it produced, or
  /// the code it reported instead of them. `literals` is the unit's
  /// buffer, laid out as `LiteralBuffer.h` says.
  ///
  /// A unit that groups leaves each group wherever its keys hashed to and
  /// says nothing about how many it met, so what it wrote is squeezed down
  /// to the groups there are: the room made for it was the table's slots,
  /// and the rows returned are fewer.
  arrow::Result<LaunchAnswer> run(ExecutionUnitFn code, ArrayRef<uint8_t> literals);

private:
  struct State;
  explicit CpuLaunchExecutor(std::unique_ptr<State> state);

  std::unique_ptr<State> state;
};

} // namespace mlir::meld

#endif // MELD_EXECUTION_CPULAUNCHEXECUTOR_H
