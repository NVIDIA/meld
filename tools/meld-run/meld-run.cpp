//===- meld-run.cpp - Meld's execution driver -------------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Runs a plan over Arrow inputs. The plan names the tables it reads and the
// types it reads them as; the command line says which file supplies each.
//
//===----------------------------------------------------------------------===//

#include "meld-builtin/Builtin.h"

#include "meld/Config.h"
#include "meld/Dialect/Codec/IR/CodecOps.h"
#include "meld/Execution/ArrowCompute.h"
#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/BoundTable.h"
#include "meld/Execution/DeviceAnswer.h"
#include "meld/Execution/DeviceRunner.h"
#include "meld/Execution/Dictionary.h"
#include "meld/Execution/EncodedColumn.h"
#include "meld/Execution/FragmentCache.h"
#include "meld/Execution/JitEngine.h"
#include "meld/Execution/PtxCompiler.h"
#include "meld/Execution/RunPlan.h"
#include "meld/Execution/Target.h"
#include "meld/Support/Fatal.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/FileUtilities.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <thread>

using namespace mlir;
using namespace mlir::meld;

namespace cl = llvm::cl;

namespace {

cl::opt<std::string> planFilename(cl::Positional, cl::desc("<plan>"), cl::init("-"));

cl::list<std::string> tableBindings("table",
                                    cl::desc("Bind a table the plan reads to a file, "
                                             "as <name>=<path>"),
                                    cl::value_desc("name=path"));

cl::list<std::string>
    wholeBuildSides("whole-build-side",
                    cl::desc("Run a table bound as a build side as one part of a whole that "
                             "holds rows, and rows with a NULL key, as "
                             "<name>=rows[,null-key-rows] or <name>=none"),
                    cl::value_desc("name=facts"));

cl::opt<std::string> schemesFilename("codec-schemes",
                                     cl::desc("Read the codec.scheme ops --encode names from "
                                              "this file"),
                                     cl::value_desc("path"));

cl::list<std::string> encodings("encode",
                                cl::desc("Encode a column of a table read, by a scheme of "
                                         "--codec-schemes, as <table>.<column>=<scheme>"),
                                cl::value_desc("table.column=scheme"));

cl::list<std::string>
    dictionaryBindings("dictionary",
                       cl::desc("Bind a dictionary domain the plan names to a file of its "
                                "strings, one to a line, as <domain>=<path>"),
                       cl::value_desc("domain=path"));

cl::opt<std::string>
    outputFilename("o",
                   cl::desc("Write the result to this file as Arrow IPC, rather than "
                            "printing it"),
                   cl::value_desc("path"));

cl::opt<unsigned> jobCount("jobs",
                           cl::desc("How many calls of a unit to run a table in on the cpu "
                                    "target, each over a share of its fragments (0 for as "
                                    "many as the machine has cores)"),
                           cl::value_desc("n"), cl::init(0));

cl::opt<int64_t>
    chunkRows("chunk-rows",
              cl::desc("Split the input into fragments of at most this many rows (0 to "
                       "take the chunks the input has). A call reads every fragment it "
                       "is given, so this does not decide how many calls there are"),
              cl::value_desc("n"), cl::init(0));

cl::opt<Target> target(
    "target", cl::desc("Where to run the plan"), cl::init(Target::Cpu),
    cl::values(clEnumValN(Target::Cpu, "cpu", "Meld's own code, on this machine"),
               clEnumValN(Target::Gpu, "gpu", "Meld's own code, compiled to PTX for an NVIDIA GPU"),
               clEnumValN(Target::Cudf, "cudf", "cuDF's kernels, on an NVIDIA GPU")));

cl::opt<unsigned> blockSize("gpu-block-size",
                            cl::desc("Threads per block on the gpu target (0 to choose one)"),
                            cl::value_desc("n"), cl::init(0));

cl::opt<unsigned> gridSize("gpu-grid-size",
                           cl::desc("Blocks per launch on the gpu target (0 to choose one)"),
                           cl::value_desc("n"), cl::init(0));

cl::opt<int64_t>
    groupTableSlots("group-table-slots",
                    cl::desc("Start a grouped unit's table at this many slots, rounded "
                             "up to a power of two (0 to guess from the rows)"),
                    cl::value_desc("n"), cl::init(0));

cl::opt<std::string>
    groupTable("group-table",
               cl::desc("The kind of table a grouped unit keeps its running totals in"),
               cl::value_desc("kind"), cl::init(mlir::meld::openAddressingGroupTableKind.str()));

cl::opt<GroupFolds>
    groupFolds("group-folds", cl::desc("How a GPU unit's lanes fold rows into their groups"),
               cl::init(GroupFolds::Warp),
               cl::values(clEnumValN(GroupFolds::Lane, "lane", "Each lane folds its own rows"),
                          clEnumValN(GroupFolds::Warp, "warp",
                                     "A warp adds up what its lanes fold into a slot first")));

cl::opt<int64_t>
    fragmentCacheBytes("fragment-cache-bytes",
                       cl::desc("Keep at most this many bytes of fragment columns in this "
                                "machine's memory, for a later query to find rather than "
                                "lay out again (-1 for a share of what the machine has, 0 "
                                "to keep none)"),
                       cl::value_desc("n"), cl::init(-1));

cl::opt<int64_t>
    gpuFragmentCacheBytes("gpu-fragment-cache-bytes",
                          cl::desc("Keep at most this many bytes of fragment columns on each "
                                   "GPU, for a later query to find rather than copy over "
                                   "again (-1 for a share of what the card has free, 0 to "
                                   "keep none)"),
                          cl::value_desc("n"), cl::init(-1));

cl::opt<bool> printFragmentCache("print-fragment-cache",
                                 cl::desc("Report what the fragment caches were asked for and "
                                          "are holding, after running"));

cl::opt<bool> printInputs("print-inputs", cl::desc("Print the tables read, before running"));

cl::opt<bool> buildJoinsFirst("build-joins-first",
                              cl::desc("Build the tables the plan's joins pair against before "
                                       "running, as a caller probing them over many runs would, "
                                       "and hand them to the run"));

#if MELD_ENABLE_CUDA
cl::opt<int> device("device", cl::desc("The GPU the gpu target runs on, as the driver numbers it"),
                    cl::value_desc("n"), cl::init(0));

cl::opt<bool> wideStringOffsets("wide-string-offsets",
                                cl::desc("Bind the strings read through 64-bit offsets, as a "
                                         "caller holding more bytes of them than 32-bit ones "
                                         "reach would"));

cl::opt<bool> deviceInputs("device-inputs",
                           cl::desc("Copy the tables read to the GPU before running, as a "
                                    "caller holding its columns there would bind them"));

cl::opt<bool> answerOnDevice("answer-on-device",
                             cl::desc("Leave each answer on the GPU, as a caller whose next step "
                                      "is there would, say whether it went through the host, "
                                      "and read it back to print it"));

cl::opt<bool> printDeviceMemory("print-device-memory",
                                cl::desc("Run on the GPU with device memory from an allocator of "
                                         "this tool's, as a system Meld runs inside would hand "
                                         "its own, and report what it gave and got back"));

cl::opt<bool> printDeviceWork("print-device-work",
                              cl::desc("Run on the GPU with a runner of this tool's, as a system "
                                       "that carries Meld's device work out itself would set, "
                                       "and list the work the run handed it"));

/// Meld's own memory, counted: how many reservations were asked for and
/// how many are still out.
class CountingAllocator : public DeviceAllocator {
public:
  arrow::Result<void *> allocate(int64_t bytes, void *stream) override {
    ARROW_ASSIGN_OR_RAISE(void *pointer, defaultDeviceAllocator().allocate(bytes, stream));
    ++allocations_;
    ++held_;
    return pointer;
  }

  void deallocate(void *pointer, int64_t bytes, void *stream) override {
    defaultDeviceAllocator().deallocate(pointer, bytes, stream);
    --held_;
  }

  std::string report() const {
    return "device memory: " + std::to_string(allocations_) + " allocations, " +
           std::to_string(held_) + " still held\n";
  }

private:
  int64_t allocations_ = 0;
  int64_t held_ = 0;
};

/// Meld's own runner, listed: each piece of work a run hands its runner, in
/// the order the run handed it over.
class ListingRunner : public DeviceRunner {
public:
  UnitLanes unitLanes() const override { return defaultDeviceRunner().unitLanes(); }

  arrow::Result<std::shared_ptr<void>> loadUnits(const std::string &ptx, StringRef card) override {
    work_ += "load units\n";
    return defaultDeviceRunner().loadUnits(ptx, card);
  }

  arrow::Status runUnit(void *units, StringRef unit, unsigned gridSize, unsigned blockSize,
                        ArrayRef<Argument> arguments) override {
    work_ += "run unit " + unit.str() + ", " + std::to_string(arguments.size()) + " arguments\n";
    return defaultDeviceRunner().runUnit(units, unit, gridSize, blockSize, arguments);
  }

  arrow::Status runOverRows(StringRef kernel, int64_t rows, ArrayRef<Argument> arguments,
                            void *stream) override {
    list(kernel, rows, "rows", arguments);
    return defaultDeviceRunner().runOverRows(kernel, rows, arguments, stream);
  }

  arrow::Status runOverTiles(StringRef kernel, int64_t tiles, int64_t tileSlots,
                             ArrayRef<Argument> arguments, void *stream) override {
    list(kernel, tiles, ("tiles of " + std::to_string(tileSlots)).c_str(), arguments);
    return defaultDeviceRunner().runOverTiles(kernel, tiles, tileSlots, arguments, stream);
  }

  arrow::Status clear(void *memory, int64_t bytes, void *stream) override {
    work_ += "clear " + std::to_string(bytes) + " bytes\n";
    return defaultDeviceRunner().clear(memory, bytes, stream);
  }

  arrow::Status wait(void *stream) override {
    work_ += "wait\n";
    return defaultDeviceRunner().wait(stream);
  }

  std::string report() const { return "device work:\n" + work_; }

private:
  void list(StringRef kernel, int64_t count, const char *unit, ArrayRef<Argument> arguments) {
    work_ += "run " + kernel.str() + " over " + std::to_string(count) + " " + unit + ", " +
             std::to_string(arguments.size()) + " arguments\n";
  }

  std::string work_;
};
#endif

#if MELD_ENABLE_NVPTX
cl::opt<bool> printPtx("print-ptx",
                       cl::desc("Compile the plan for a GPU, print the PTX and stop. Needs no "
                                "GPU and reads no tables"));

cl::opt<std::string>
    architecture("gpu-arch", cl::desc("The compute capability to compile PTX for, as in sm_80"),
                 cl::value_desc("sm_XX"), cl::init(defaultArchitecture));

cl::opt<UnitLanes>
    lanes("lanes", cl::desc("With --print-ptx, how a GPU thread gets the rows it processes"),
          cl::init(UnitLanes::Grid),
          cl::values(clEnumValN(UnitLanes::Grid, "grid", "From its position in the kernel's grid"),
                     clEnumValN(UnitLanes::External, "external",
                                "From a meld_thread_rows function that the caller links in")));
#endif

/// A dictionary read from a file, one string to a line, each string's code
/// being the line it is on. Enough to run a plan against; a store is where
/// one comes from otherwise.
class FileDictionary : public Dictionary {
public:
  FileDictionary(StringRef domain, std::vector<std::string> values)
      : domain_(domain), values_(std::move(values)) {
    for (auto [code, value] : llvm::enumerate(values_))
      codes_.try_emplace(value, static_cast<int32_t>(code));
  }

  StringRef domain() const override { return domain_; }

  int64_t size() const override { return static_cast<int64_t>(values_.size()); }

  int32_t encode(std::string_view value) const override {
    const auto code = codes_.find(StringRef(value.data(), value.size()));
    return code == codes_.end() ? notInDictionary : code->second;
  }

  std::string_view decode(int32_t code) const override {
    if (code < 0 || code >= size())
      fatal(Twine("the dictionary of '") + domain_ + "' has no code " + Twine(code));
    return values_[code];
  }

private:
  std::string domain_;
  std::vector<std::string> values_;
  llvm::StringMap<int32_t> codes_;
};

/// `table` with each string column's offsets 64-bit rather than 32-bit.
arrow::Result<std::shared_ptr<arrow::Table>>
widenStringOffsets(std::shared_ptr<arrow::Table> table) {
  ARROW_RETURN_NOT_OK(initializeCompute());
  for (int index = 0; index < table->num_columns(); ++index) {
    std::shared_ptr<arrow::Field> field = table->field(index);
    if (field->type()->id() != arrow::Type::STRING)
      continue;
    ARROW_ASSIGN_OR_RAISE(arrow::Datum widened,
                          arrow::compute::Cast(table->column(index), arrow::large_utf8()));
    ARROW_ASSIGN_OR_RAISE(table, table->SetColumn(index, field->WithType(arrow::large_utf8()),
                                                  widened.chunked_array()));
  }
  return table;
}

} // namespace

int main(int argc, char **argv) {
  registerBuiltinLowering();
  registerBuiltinExecution();

  llvm::InitLLVM lifetime(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "Meld execution driver\n");

  std::string errorMessage;
  auto planBuffer = openInputFile(planFilename, &errorMessage);
  if (!planBuffer) {
    llvm::errs() << "meld-run: " << errorMessage << "\n";
    return 1;
  }

  DialectRegistry registry;
  registerJitDialects(registry);
#if MELD_ENABLE_NVPTX
  registerPtxDialects(registry);
#endif
  MLIRContext context(registry);

  llvm::SourceMgr sourceManager;
  sourceManager.AddNewSourceBuffer(std::move(planBuffer), SMLoc());
  SourceMgrDiagnosticHandler diagnosticHandler(sourceManager, &context);

  auto module = parseSourceFile<ModuleOp>(sourceManager, &context);
  if (!module)
    return 1;

  DictionaryMap dictionaries;
  for (StringRef binding : dictionaryBindings) {
    auto [domain, path] = binding.split('=');
    if (path.empty()) {
      llvm::errs() << "meld-run: expected --dictionary <domain>=<path>, got '" << binding << "'\n";
      return 1;
    }

    auto buffer = openInputFile(path, &errorMessage);
    if (!buffer) {
      llvm::errs() << "meld-run: could not read the dictionary of '" << domain
                   << "': " << errorMessage << "\n";
      return 1;
    }

    SmallVector<StringRef> lines;
    buffer->getBuffer().rtrim('\n').split(lines, '\n');
    dictionaries[domain] = std::make_shared<FileDictionary>(
        domain, std::vector<std::string>(lines.begin(), lines.end()));
  }

#if MELD_ENABLE_NVPTX
  // Compiling a plan for a GPU does not need one, and neither does reading
  // what came out, so this happens before any table is opened.
  if (printPtx) {
    auto ptx = compileToPtx(*module, architecture, &dictionaries, /*optimise=*/3,
                            alwaysGroupTable(groupTable), lanes, groupFolds);
    if (failed(ptx))
      return 1;
    llvm::outs() << *ptx;
    return 0;
  }
#endif

  llvm::StringMap<std::string> pathsByTable;
  for (StringRef binding : tableBindings) {
    auto [name, path] = binding.split('=');
    if (path.empty()) {
      llvm::errs() << "meld-run: expected --table <name>=<path>, got '" << binding << "'\n";
      return 1;
    }
    pathsByTable[name] = std::string(path);
  }

  OwningOpRef<ModuleOp> schemes;
  if (!schemesFilename.empty()) {
    schemes = parseSourceFile<ModuleOp>(schemesFilename, ParserConfig(&context));
    if (!schemes)
      return 1;
  }

  // Each table's columns to encode, and the scheme of each.
  llvm::StringMap<SmallVector<std::pair<std::string, codec::SchemeOp>>> encodingsByTable;
  for (StringRef encoding : encodings) {
    auto [column, schemeName] = encoding.split('=');
    auto [table, columnName] = column.rsplit('.');
    if (schemeName.empty() || columnName.empty()) {
      llvm::errs() << "meld-run: expected --encode <table>.<column>=<scheme>, got '" << encoding
                   << "'\n";
      return 1;
    }
    schemeName.consume_front("@");
    auto schemeOp =
        schemes
            ? dyn_cast_or_null<codec::SchemeOp>(SymbolTable::lookupSymbolIn(*schemes, schemeName))
            : codec::SchemeOp();
    if (!schemeOp) {
      llvm::errs() << "meld-run: no codec.scheme @" << schemeName << " in --codec-schemes\n";
      return 1;
    }
    encodingsByTable[table].emplace_back(columnName.str(), schemeOp);
  }

  // A plan states the type of every column it reads, so the files only have
  // to supply values.
  auto inputs = planInputs(*module);
  if (failed(inputs))
    return 1;

  // One file is read per table however many roots read it, with every
  // column any of them asks for: a root that reads fewer, or reads them in
  // another order, is given its own view of the one table.
  auto bind = tablesToBind(*inputs, module->getLoc());
  if (failed(bind))
    return 1;

  llvm::StringMap<BoundTable> tables;
  for (const auto &[name, schema] : *bind) {
    auto path = pathsByTable.find(name);
    if (path == pathsByTable.end()) {
      llvm::errs() << "meld-run: no file bound to table '" << name << "'; pass --table " << name
                   << "=<path>\n";
      return 1;
    }

    auto table = readTable(path->second, schema);
    if (!table.ok()) {
      llvm::errs() << "meld-run: could not read table '" << name << "' from " << path->second
                   << ": " << table.status().message() << "\n";
      return 1;
    }

    if (printInputs)
      llvm::outs() << name << " = " << (*table)->ToString() << "\n";

    if (wideStringOffsets) {
      auto widened = widenStringOffsets(*table);
      if (!widened.ok()) {
        llvm::errs() << "meld-run: could not widen the string offsets of table '" << name
                     << "': " << widened.status().message() << "\n";
        return 1;
      }
      table = std::move(widened);
    }

    auto bound = BoundTable::fromArrow(**table);
    if (!bound.ok()) {
      llvm::errs() << "meld-run: could not bind table '" << name
                   << "': " << bound.status().message() << "\n";
      return 1;
    }

    for (const auto &[columnName, schemeOp] : encodingsByTable.lookup(name)) {
      auto column = llvm::find_if(bound->columns, [&](const BoundColumn &column) {
        return column.field->name() == columnName;
      });
      if (column == bound->columns.end()) {
        llvm::errs() << "meld-run: --encode names column '" << columnName << "' of table '" << name
                     << "', which the plan does not read\n";
        return 1;
      }
      auto encoded = encodeColumn(*column, schemeOp);
      if (!encoded.ok()) {
        llvm::errs() << "meld-run: could not encode '" << columnName << "' of table '" << name
                     << "': " << encoded.status().message() << "\n";
        return 1;
      }
      *column = std::move(*encoded);
    }

#if MELD_ENABLE_CUDA
    if (deviceInputs) {
      bound = tableToDevice(*bound);
      if (!bound.ok()) {
        llvm::errs() << "meld-run: could not copy table '" << name
                     << "' to the GPU: " << bound.status().message() << "\n";
        return 1;
      }
    }
#endif
    tables[name] = std::move(*bound);
  }

  for (const auto &encoded : encodingsByTable)
    if (!tables.count(encoded.getKey())) {
      llvm::errs() << "meld-run: --encode names table '" << encoded.getKey()
                   << "', which the plan does not read\n";
      return 1;
    }

  RunOptions options;
  options.target = target;
  options.threads =
      jobCount ? jobCount.getValue() : std::max(1u, std::thread::hardware_concurrency());
  options.chunkRows = chunkRows;
#if MELD_ENABLE_CUDA
  options.device = device;
#endif
  options.blockSize = blockSize;
  options.gridSize = gridSize;
  options.groupTableSlots = groupTableSlots;
  options.chooseGroupTable = alwaysGroupTable(groupTable);
  options.groupFolds = groupFolds;
  llvm::StringSet<> joinedOnRight = tablesJoinedOnRight(*module);
  for (StringRef binding : wholeBuildSides) {
    auto [name, facts] = binding.split('=');
    if (!joinedOnRight.contains(name)) {
      llvm::errs() << "meld-run: --whole-build-side names '" << name
                   << "', which no join reads on its right\n";
      return 1;
    }
    WholeBuildSide whole;
    SmallVector<StringRef> said;
    facts.split(said, ',');
    bool understood = true;
    for (StringRef fact : said) {
      if (fact == "rows")
        whole.holdsRows = true;
      else if (fact == "null-key-rows")
        whole.holdsNullKeyRows = true;
      else if (fact != "none" || said.size() != 1)
        understood = false;
    }
    // A row with a NULL key is a row.
    if (!understood || (whole.holdsNullKeyRows && !whole.holdsRows)) {
      llvm::errs() << "meld-run: expected --whole-build-side <name>=rows[,null-key-rows] or "
                      "<name>=none, got '"
                   << binding << "'\n";
      return 1;
    }
    options.wholeBuildSides[name] = whole;
  }
  if (fragmentCacheBytes >= 0)
    options.hostFragmentCacheBytes = fragmentCacheBytes;
  if (gpuFragmentCacheBytes >= 0)
    options.deviceFragmentCacheBytes = gpuFragmentCacheBytes;
#if MELD_ENABLE_CUDA
  CountingAllocator counted;
  if (printDeviceMemory)
    options.deviceAllocator = &counted;
  ListingRunner listed;
  if (printDeviceWork)
    setDeviceRunner(&listed);
#endif
  if (buildJoinsFirst) {
    auto built = buildJoinTables(*module, *inputs, tables, dictionaries, options);
    if (failed(built))
      return 1;
    options.joinTables = std::move(*built);
  }

  std::vector<std::shared_ptr<arrow::Table>> outputs;
  bool ranOnDevice = false;
#if MELD_ENABLE_CUDA
  if (answerOnDevice) {
    auto answers = runPlanForDeviceResult(*module, *inputs, tables, dictionaries, options);
    if (failed(answers))
      return 1;
    for (const DeviceAnswer &answer : *answers) {
      llvm::outs() << "answer: " << answer.table.rows << " rows "
                   << (answer.copiedOver ? "copied to" : "left on") << " the GPU\n";
      auto readBack = [&]() -> arrow::Result<std::shared_ptr<arrow::Table>> {
        ARROW_ASSIGN_OR_RAISE(BoundTable onHost, tableToHost(answer.table));
        return onHost.toArrow();
      };
      auto read = readBack();
      if (!read.ok()) {
        llvm::errs() << "meld-run: could not read the answer back from the GPU: "
                     << read.status().message() << "\n";
        return 1;
      }
      outputs.push_back(std::move(*read));
    }
    ranOnDevice = true;
  }
#endif
  if (!ranOnDevice) {
    auto ran = runPlan(*module, *inputs, tables, dictionaries, options);
    if (failed(ran))
      return 1;
    outputs = std::move(*ran);
  }

  for (const auto &output : outputs) {
    if (outputFilename.empty()) {
      llvm::outs() << output->ToString() << "\n";
      continue;
    }
    if (arrow::Status status = writeTable(outputFilename, *output); !status.ok()) {
      llvm::errs() << "meld-run: could not write " << outputFilename << ": " << status.message()
                   << "\n";
      return 1;
    }
  }

  // After the answer, because the answer is what was asked for.
  if (printFragmentCache)
    llvm::outs() << fragmentCacheReport();
#if MELD_ENABLE_CUDA
  if (printDeviceMemory)
    llvm::outs() << counted.report();
  if (printDeviceWork)
    llvm::outs() << listed.report();
#endif

  return 0;
}
