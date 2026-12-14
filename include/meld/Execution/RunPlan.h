//===- RunPlan.h - Running a plan over Arrow tables -------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_RUNPLAN_H
#define MELD_EXECUTION_RUNPLAN_H

#include "meld/Conversion/MeldToExecutionUnit.h"
#include "meld/Execution/BoundTable.h"
#include "meld/Execution/DeviceMemory.h"
#include "meld/Execution/Dictionary.h"
#include "meld/Execution/Target.h"
#include "meld/Runtime/JoinTable.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <arrow/type_fwd.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mlir::meld {

/// What one scan reads, and what it needs to be told to read it.
struct ScanInput {
  /// The table the scan names.
  std::string tableName;

  /// The schema it is read with. A plan states the type of every column it
  /// reads, so this is known before any data is.
  std::shared_ptr<arrow::Schema> schema;
};

/// What one root reads: one entry per scan in it, in the order a unit
/// counts its inputs, which `scansOf` decides.
using RootInput = std::vector<ScanInput>;

/// One entry per root, in the order the roots read. Two roots may name the
/// same table, and each still says how it reads it.
using PlanInputs = std::vector<RootInput>;

/// What each root of the plans in `module` reads. Read before compiling,
/// because compiling replaces the plans with the code that runs them.
FailureOr<PlanInputs> planInputs(ModuleOp module);

/// The tables the joins of the plans in `module` read on their right, the
/// only ones `RunOptions::wholeBuildSides` may name. Read before compiling,
/// for the reason `planInputs` is.
llvm::StringSet<> tablesJoinedOnRight(ModuleOp module);

/// A table a plan names, and every column any of its roots reads of it.
struct TableInput {
  std::string tableName;
  std::shared_ptr<arrow::Schema> schema;
};

/// What a caller has to bind: one entry per table the plan names, in the
/// order it first names them, holding the union of the columns its scans
/// read.
///
/// A table is bound once however many scans read it, so what is bound has
/// to cover all of them rather than being any one scan's own schema — and
/// `runPlan` picks each scan's columns back out of what it was given, in
/// that scan's own order. Where two scans name the same column the field
/// admits NULL if either of them reads it as nullable; each scan's own
/// promise about NULLs is tested against the values when it reads.
///
/// Fails where two scans read one column of one table at different types,
/// which no single bound table could satisfy, reporting it against `loc`.
FailureOr<std::vector<TableInput>> tablesToBind(const PlanInputs &inputs, Location loc);

/// The tables a plan's joins pair against, built ahead of the runs of
/// it that probe them, so that each run reads them rather than building
/// them afresh. What `buildJoinTables` answers with.
class BuiltJoinTables;

/// How a plan is to be run.
struct RunOptions {
  /// Where the execution units run.
  Target target = Target::Cpu;

  /// How many calls of a unit a table is run in on the CPU, each over a
  /// share of the table's fragments. The calls are independent, so this is
  /// where the parallelism is there; on a GPU the threads within one
  /// launch are, and every fragment a card is given goes over in one call.
  unsigned threads = 1;

  /// The most rows a fragment may have, splitting the ones the table
  /// arrived with. Zero takes them as they are.
  ///
  /// It no longer says how many calls of a unit there are: the fragments a
  /// call is to read go over to it together, so fragmenting a table finer
  /// is only about how its rows are reached.
  ///
  /// Only the table a root reads first is fragmented. Every other is read
  /// whole by every call, so fragmenting it would make fragments without
  /// making anything of them.
  int64_t chunkRows = 0;

  /// The GPU the GPU target runs on, as the driver numbers it. A bound
  /// column already on a GPU has to be on this one.
  int device = 0;

  /// The launch shape for the GPU target. Zero picks one from the number of
  /// rows there are to get through.
  unsigned blockSize = 0;
  unsigned gridSize = 0;

  /// The slots a grouped unit's table starts with, or zero for the table
  /// to be sized from the rows. What a kind makes of the number is its
  /// own: the hash table rounds it up to a power of two.
  int64_t groupTableSlots = 0;

  /// The groups a grouped unit is expected to meet over all the tables it
  /// is run over, as the caller estimates them, or zero for no estimate.
  /// A launch's table starts with room for as many of them as its rows can
  /// hold, where that is more than it would start with otherwise.
  int64_t expectedGroups = 0;

  GroupTableChooser chooseGroupTable = alwaysGroupTable(openAddressingGroupTableKind);

  /// How the GPU target's lanes fold rows into their groups.
  GroupFolds groupFolds = GroupFolds::Warp;

  /// The text the module was parsed from, which the code compiled for it is
  /// kept by in place of the module printed, with the schemes the run binds
  /// its encoded columns by; or empty for the module to be printed. A caller
  /// running one plan over many batches has the text already, and printing
  /// the module costs more than running it over a small batch.
  std::string planKey;

  /// How many bytes of fragment columns to keep in this machine's memory,
  /// and how many on each card. Nothing leaves each cache the default it
  /// picks for itself, a share of the memory it holds in; zero is a cache
  /// that keeps nothing.
  ///
  /// The caches last as long as the process rather than as long as a run,
  /// like the caches of compiled code, so this is a setting a run passes
  /// on rather than one it owns: what a query says holds for the queries
  /// after it too.
  std::optional<int64_t> hostFragmentCacheBytes;
  std::optional<int64_t> deviceFragmentCacheBytes;

  /// Where a run on a GPU takes the device memory it makes: the copies of
  /// columns it is given in this machine's memory, the room its answer is
  /// written in, its group tables and the arrays a launch is handed. Null
  /// is Meld's own allocator. A system Meld runs inside hands its own, so
  /// that what Meld takes is counted and pooled with the rest of what that
  /// system takes; it has to last the run, and nothing it gives is kept
  /// past it, the copies a card would otherwise keep included.
  DeviceAllocator *deviceAllocator = nullptr;

  /// The tables `buildJoinTables` built for this plan over the tables
  /// this run binds as its build sides, which it then reads rather than
  /// building its own. Null for the run to build them.
  std::shared_ptr<const BuiltJoinTables> joinTables;

  /// Of a table bound as one part of a build side, by its name, what a
  /// mark join answers by of the whole: a row of the probe side that pairs
  /// with nothing in the part may still have compared NULL with a row of
  /// another. A table not named is a build side whole. Only a table a join
  /// reads on its right may be named, and a mark join pairing it by loops
  /// refuses it.
  llvm::StringMap<WholeBuildSide> wholeBuildSides;
};

/// Compiles the plans in `module` and runs them over `tables`, which are
/// bound by the names `tablesToBind` reported. One table comes back per
/// root, in the order the roots appear. `module` is consumed.
///
/// `inputs` is what `planInputs` read off this same module, which the caller
/// has already needed in order to produce `tables` at all. A bound table
/// may hold more columns than a scan reads, and hold them in another
/// order: each scan is given the columns `inputs` says it reads.
///
/// `dictionaries` binds the domains the plan names, which is what the
/// strings it compares against are encoded with. It is read while the plan
/// is compiled rather than while it runs: a string is a code by the time
/// the plan is lowered, and that code goes into the plan's literal buffer
/// like any other value, so two plans are the same units whichever
/// strings they name and whichever dictionary resolved them.
///
/// An input table is read in fragments, and the fragments of the table a
/// root reads first are dealt out among the calls of the compiled unit
/// that are to read them: a share apiece to the CPU threads, or everything
/// a card is to read in the one launch. The calls are independent, which
/// is where the parallelism is. What runs them, and how many at once,
/// `options` says.
///
/// Every other table a root reads goes to each of those calls whole,
/// because a row of it may pair with a row of any fragment of the first.
///
/// A bound column may be on the GPU already, for a run on the GPU, and
/// may be encoded, which the plan is compiled to read as it is.
FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
runPlan(ModuleOp module, const PlanInputs &inputs, const llvm::StringMap<BoundTable> &tables,
        const DictionaryMap &dictionaries, const RunOptions &options);

/// The same, over tables of Arrow's.
FailureOr<std::vector<std::shared_ptr<arrow::Table>>>
runPlan(ModuleOp module, const PlanInputs &inputs,
        const llvm::StringMap<std::shared_ptr<arrow::Table>> &tables,
        const DictionaryMap &dictionaries, const RunOptions &options);

/// A root's answer left on the GPU, a chunk per column, in memory from
/// `RunOptions::deviceAllocator`.
struct DeviceAnswer {
  BoundTable table;

  /// Whether the answer was worked out on the host and copied over. It is
  /// where a root folds an ungrouped aggregate's running totals, averages,
  /// chooses among its columns, decodes or orders them; a root that groups
  /// or does not aggregate, and answers with its unit's columns as they
  /// stand, never leaves the card.
  bool copiedOver = false;
};

/// `runPlan` on the GPU target, leaving every root's answer on the card
/// for a caller whose next step is there too. A unit that groups has its
/// groups packed on the card, in the order of the slots they took rather
/// than the order of their keys the host answers in. The work that wrote
/// the answers is finished by the time it returns, so a caller may read
/// them on a stream of its own straight away.
FailureOr<std::vector<DeviceAnswer>>
runPlanForDeviceResult(ModuleOp module, const PlanInputs &inputs,
                       const llvm::StringMap<BoundTable> &tables, const DictionaryMap &dictionaries,
                       const RunOptions &options);

/// What a run fails with on an arithmetic overflow: an error of the query
/// rather than of Meld, for the caller to raise as it raises its own.
inline constexpr llvm::StringLiteral overflowError = "arithmetic overflow";

/// Builds every join's table over `tables`, which need bind only the build
/// sides, for later runs binding the same tables to take as
/// `RunOptions::joinTables`. On the GPU, tables stay on the card in memory
/// from `options.deviceAllocator`, which must outlive the result.
FailureOr<std::shared_ptr<const BuiltJoinTables>>
buildJoinTables(ModuleOp module, const PlanInputs &inputs,
                const llvm::StringMap<BoundTable> &tables, const DictionaryMap &dictionaries,
                const RunOptions &options);

} // namespace mlir::meld

#endif // MELD_EXECUTION_RUNPLAN_H
