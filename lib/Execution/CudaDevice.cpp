//===- CudaDevice.cpp - Running compiled units on a GPU --------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/CudaDevice.h"

#if MELD_ENABLE_CUDA

#include "meld/Execution/ArrowTable.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Runtime/DeviceRuntime.h"
#include "meld/Runtime/GroupTable.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/ManagedStatic.h"

#include <arrow/api.h>

#include <cuda.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <optional>

using namespace mlir;
using namespace mlir::meld;

namespace {

/// Turns a driver result into a status, naming what was being attempted.
/// The driver reports failures by return code and says why only if asked,
/// so asking is done here rather than at each of the many call sites.
arrow::Status check(CUresult result, const char *what) {
  if (result == CUDA_SUCCESS)
    return arrow::Status::OK();

  const char *name = nullptr;
  const char *description = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &description);
  return arrow::Status::ExecutionError("could not ", what,
                                       " on the GPU: ", name ? name : "unknown error",
                                       description ? ": " : "", description ? description : "");
}

#define MELD_CUDA_RETURN_NOT_OK(expression, what) ARROW_RETURN_NOT_OK(check((expression), (what)))

/// A device allocation, freed when it goes out of scope. A launch's worth
/// of these are made and dropped per launch, which is the price of Arrow
/// buffers living on the host.
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  DeviceBuffer(DeviceBuffer &&other) noexcept : pointer(std::exchange(other.pointer, 0)) {}
  DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
    std::swap(pointer, other.pointer);
    return *this;
  }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  ~DeviceBuffer() {
    if (pointer)
      cuMemFree(pointer);
  }

  /// Room for `bytes` on the device, holding whatever was there before.
  static arrow::Result<DeviceBuffer> allocate(int64_t bytes) {
    DeviceBuffer buffer;
    int64_t reserved = reservedFor(bytes);
    CUresult allocated = cuMemAlloc(&buffer.pointer, reserved);
    if (allocated == CUDA_SUCCESS)
      return buffer;

    // The driver does not say how much was free, and an extra round trip
    // costs nothing on an error path.
    size_t free = 0;
    size_t total = 0;
    if (allocated != CUDA_ERROR_OUT_OF_MEMORY || cuMemGetInfo(&free, &total) != CUDA_SUCCESS)
      return check(allocated, "reserve memory");
    return arrow::Status::OutOfMemory("could not reserve ", reserved, " bytes on the GPU: ", free,
                                      " of ", total, " bytes are free");
  }

  /// A device buffer holding a copy of `bytes` of host memory.
  static arrow::Result<DeviceBuffer> copyOf(const void *host, int64_t bytes) {
    ARROW_ASSIGN_OR_RAISE(DeviceBuffer buffer, allocate(bytes));
    if (bytes > 0)
      MELD_CUDA_RETURN_NOT_OK(cuMemcpyHtoD(buffer.get(), host, bytes), "copy a buffer to");
    return buffer;
  }

  /// A device buffer of `bytes`, cleared. An output buffer starts this way
  /// because a unit only ever sets bits in a bitmap, and an unset validity
  /// bit reads as NULL, which is what an unwritten row is. The whole
  /// reservation is cleared, padding included, so that a word-wide write to
  /// the last few bits of a bitmap reads nothing undefined.
  static arrow::Result<DeviceBuffer> zeroed(int64_t bytes) {
    ARROW_ASSIGN_OR_RAISE(DeviceBuffer buffer, allocate(bytes));
    MELD_CUDA_RETURN_NOT_OK(cuMemsetD8(buffer.get(), 0, reservedFor(bytes)), "clear a buffer on");
    return buffer;
  }

  CUdeviceptr get() const { return pointer; }

private:
  /// Rounded up, and never nothing. A zero-length column is still a column
  /// and a launch still wants a pointer for it; and a bitmap is written a
  /// 32-bit word at a time, because that is the smallest a card will write
  /// atomically, so the last few rows of one can reach past where their
  /// bits end.
  static int64_t reservedFor(int64_t bytes) { return (std::max<int64_t>(bytes, 1) + 7) / 8 * 8; }

  CUdeviceptr pointer = 0;
};

/// The buffers of one column as they sit on the device, kept alive for as
/// long as the launch that reads them.
struct DeviceColumn {
  DeviceBuffer values;
  DeviceBuffer validity;
  bool hasValidity = false;
};

/// One table on the device: its columns, and the array of pointers a unit
/// is handed to reach them. A column with no validity bitmap contributes a
/// null pointer, which is how a unit reads "nothing here is NULL".
struct DeviceTable {
  DeviceTable() = default;
  DeviceTable(const DeviceTable &) = delete;
  DeviceTable &operator=(const DeviceTable &) = delete;

  /// Moving one is stealing its allocations, which cannot fail. Said
  /// outright because a launch holds a table per fragment in a vector, and
  /// a vector that cannot be sure a move is safe copies instead — which a
  /// device allocation does not allow.
  DeviceTable(DeviceTable &&) noexcept = default;
  DeviceTable &operator=(DeviceTable &&) noexcept = default;

  std::vector<DeviceColumn> columns;
  llvm::SmallVector<CUdeviceptr> pointers;

  void add(DeviceColumn column) {
    pointers.push_back(column.values.get());
    pointers.push_back(column.hasValidity ? column.validity.get() : 0);
    columns.push_back(std::move(column));
  }

  int64_t pointerBytes() const {
    return static_cast<int64_t>(pointers.size() * sizeof(CUdeviceptr));
  }
};

/// Room for the rows a launch may produce, on both sides: the device
/// buffers a unit fills, and the host arrays waiting to receive them.
struct LaunchOutputs {
  DeviceTable device;
  std::vector<std::shared_ptr<arrow::ArrayData>> host;
};

/// Every fragment of a launch as it sits on the device, and the two arrays
/// a unit reads them through: one pointer per fragment to that fragment's
/// columns, and one row count per fragment beside it.
///
/// A unit is handed the fragments together rather than one at a time
/// because the alternative is a launch each: a kernel to start, a set of
/// buffers to reserve and a row of running totals to fold afterwards, for
/// every record batch of a table, however few devices there were to spread
/// them over.
struct DeviceFragments {
  /// Each fragment's columns, held because the launch reads them.
  std::vector<DeviceTable> tables;

  /// Each fragment's array of column pointers, on the device: a unit
  /// reaches a column through two loads, so the array has to be where the
  /// second of them can read it.
  std::vector<DeviceBuffer> columnTables;

  DeviceBuffer inputs;
  DeviceBuffer inputRows;
  int64_t count = 0;
};

/// Copies one fragment's columns to the device.
arrow::Result<DeviceTable> fragmentToDevice(const arrow::RecordBatch &fragment) {
  DeviceTable inputs;
  for (int column = 0; column < fragment.num_columns(); ++column) {
    // Arrow's own offset is not passed on, so an array that does not start
    // at row zero is compacted first, exactly as on the CPU.
    std::shared_ptr<arrow::Array> array = fragment.column(column);
    if (array->offset() != 0) {
      ARROW_ASSIGN_OR_RAISE(array, arrow::Concatenate({array}));
    }
    const arrow::ArrayData &data = *array->data();

    DeviceColumn copied;
    if (data.buffers.size() > 1 && data.buffers[1]) {
      ARROW_ASSIGN_OR_RAISE(copied.values,
                            DeviceBuffer::copyOf(data.buffers[1]->data(), data.buffers[1]->size()));
    } else {
      ARROW_ASSIGN_OR_RAISE(copied.values, DeviceBuffer::allocate(0));
    }
    // Arrow leaves the validity bitmap out when nothing is NULL.
    if (!data.buffers.empty() && data.buffers[0]) {
      ARROW_ASSIGN_OR_RAISE(copied.validity,
                            DeviceBuffer::copyOf(data.buffers[0]->data(), data.buffers[0]->size()));
      copied.hasValidity = true;
    }

    inputs.add(std::move(copied));
  }
  return inputs;
}

/// Copies every fragment of a launch to the device, along with the two
/// arrays that say where each one's columns are and how far they run.
arrow::Result<DeviceFragments>
inputsToDevice(ArrayRef<std::shared_ptr<arrow::RecordBatch>> fragments) {
  DeviceFragments copied;
  copied.count = static_cast<int64_t>(fragments.size());

  llvm::SmallVector<CUdeviceptr> columnTablePointers;
  llvm::SmallVector<int64_t> rows;
  for (const std::shared_ptr<arrow::RecordBatch> &fragment : fragments) {
    ARROW_ASSIGN_OR_RAISE(DeviceTable table, fragmentToDevice(*fragment));
    ARROW_ASSIGN_OR_RAISE(DeviceBuffer columnTable,
                          DeviceBuffer::copyOf(table.pointers.data(), table.pointerBytes()));

    columnTablePointers.push_back(columnTable.get());
    rows.push_back(fragment->num_rows());
    copied.tables.push_back(std::move(table));
    copied.columnTables.push_back(std::move(columnTable));
  }

  ARROW_ASSIGN_OR_RAISE(
      copied.inputs,
      DeviceBuffer::copyOf(columnTablePointers.data(),
                           static_cast<int64_t>(columnTablePointers.size() * sizeof(CUdeviceptr))));
  ARROW_ASSIGN_OR_RAISE(
      copied.inputRows,
      DeviceBuffer::copyOf(rows.data(), static_cast<int64_t>(rows.size() * sizeof(int64_t))));
  return copied;
}

/// The bytes `rows` rows of `type` occupy in a values buffer, laid out as
/// Arrow lays one out: one element per row, except a boolean column,
/// which is a bitmap.
int64_t valuesBytesFor(const arrow::DataType &type, int64_t rows) {
  if (type.id() == arrow::Type::BOOL)
    return arrow::bit_util::BytesForBits(rows);
  const auto &fixedWidth = static_cast<const arrow::FixedWidthType &>(type);
  return arrow::bit_util::BytesForBits(static_cast<int64_t>(fixedWidth.bit_width()) * rows);
}

/// Reserves room for `capacity` rows of `schema` on the device and on the
/// host.
arrow::Result<LaunchOutputs> allocateOutputs(const arrow::Schema &schema, int64_t capacity) {
  LaunchOutputs outputs;
  for (const std::shared_ptr<arrow::Field> &field : schema.fields()) {
    std::shared_ptr<arrow::Buffer> values;
    if (field->type()->id() == arrow::Type::BOOL) {
      ARROW_ASSIGN_OR_RAISE(values, arrow::AllocateEmptyBitmap(capacity));
    } else {
      ARROW_ASSIGN_OR_RAISE(values,
                            arrow::AllocateBuffer(valuesBytesFor(*field->type(), capacity)));
    }
    std::shared_ptr<arrow::Buffer> validity;
    if (field->nullable()) {
      ARROW_ASSIGN_OR_RAISE(validity, arrow::AllocateEmptyBitmap(capacity));
    }

    DeviceColumn allocated;
    ARROW_ASSIGN_OR_RAISE(allocated.values, DeviceBuffer::zeroed(values->size()));
    if (validity) {
      ARROW_ASSIGN_OR_RAISE(allocated.validity, DeviceBuffer::zeroed(validity->size()));
      allocated.hasValidity = true;
    }

    outputs.device.add(std::move(allocated));
    outputs.host.push_back(
        arrow::ArrayData::Make(field->type(), capacity, {std::move(validity), std::move(values)}));
  }
  return outputs;
}

/// A group table over a launch's output buffers: the claims a slot is
/// taken with, and the descriptor the runtime reads to find the columns.
/// The columns are the output buffers themselves, which is why there is
/// no room here for values.
struct DeviceGroupTable {
  DeviceBuffer claims;
  DeviceBuffer columns;
  DeviceBuffer descriptor;

  /// How wide one value of each column is, which is all the runtime is
  /// told about a column: all it does with a value is move it from one
  /// slot to another.
  llvm::SmallVector<int32_t> widths;

  int64_t slots = 0;
};

/// Puts a group table over `outputs`, which must have room for `slots`
/// slots, and adds it to what the launch is handed. The claims arrive
/// cleared, which reads as an empty table.
arrow::Result<DeviceGroupTable> groupTableToDevice(const arrow::Schema &schema,
                                                   LaunchOutputs &outputs, GroupShape groups,
                                                   int64_t slots) {
  DeviceGroupTable table;
  table.slots = slots;

  llvm::SmallVector<MeldColumn> columns;
  for (auto [field, column] : llvm::zip_equal(schema.fields(), outputs.device.columns)) {
    std::optional<int32_t> bytes = valueBytesOf(*field->type());
    if (!bytes)
      return arrow::Status::NotImplemented("no grouping of a column of type ",
                                           field->type()->ToString());
    table.widths.push_back(*bytes);
    columns.push_back(MeldColumn{
        reinterpret_cast<void *>(column.values.get()),
        reinterpret_cast<uint8_t *>(column.hasValidity ? column.validity.get() : 0), *bytes});
  }

  ARROW_ASSIGN_OR_RAISE(table.claims,
                        DeviceBuffer::zeroed(slots * static_cast<int64_t>(sizeof(MeldSlotClaim))));
  int64_t columnBytes = static_cast<int64_t>(columns.size() * sizeof(MeldColumn));
  ARROW_ASSIGN_OR_RAISE(table.columns, DeviceBuffer::copyOf(columns.data(), columnBytes));

  MeldGroupTable described{reinterpret_cast<const MeldColumn *>(table.columns.get()),
                           static_cast<int32_t>(columns.size()), groups.keyColumns,
                           reinterpret_cast<void *>(table.claims.get()), slots};
  ARROW_ASSIGN_OR_RAISE(table.descriptor, DeviceBuffer::copyOf(&described, sizeof(described)));

  // What the columns cannot say about the table follows them, exactly as
  // on the CPU: one more pointer after the last column's pair.
  outputs.device.pointers.push_back(table.descriptor.get());
  return table;
}

/// Runs `function` over every fragment of `inputs` and answers how many
/// rows it wrote into `outputs`.
arrow::Result<int64_t> launch(CUfunction function, const DeviceFragments &inputs,
                              const DeviceTable &outputs, GpuLaunchShape shape) {
  // The output table is an array of pointers, and a unit reads it the same
  // way it reads anything else, so it has to be on the device too. The
  // input side is already there: its arrays were built as the fragments
  // were copied over.
  ARROW_ASSIGN_OR_RAISE(DeviceBuffer outputTable,
                        DeviceBuffer::copyOf(outputs.pointers.data(), outputs.pointerBytes()));
  ARROW_ASSIGN_OR_RAISE(DeviceBuffer writtenRows, DeviceBuffer::zeroed(sizeof(int64_t)));

  // The lanes work out their own rows from here, so what the kernel is
  // told is the whole range: start at nothing, step by one lane.
  int64_t start = 0;
  int64_t stride = 1;
  int64_t fragments = inputs.count;
  CUdeviceptr inputTablePointer = inputs.inputs.get();
  CUdeviceptr inputRowsPointer = inputs.inputRows.get();
  CUdeviceptr outputTablePointer = outputTable.get();
  CUdeviceptr writtenRowsPointer = writtenRows.get();
  void *arguments[] = {&start,
                       &stride,
                       &fragments,
                       &inputTablePointer,
                       &inputRowsPointer,
                       &outputTablePointer,
                       &writtenRowsPointer};

  MELD_CUDA_RETURN_NOT_OK(cuLaunchKernel(function, shape.gridSize, 1, 1, shape.blockSize, 1, 1,
                                         /*sharedMemBytes=*/0, /*stream=*/nullptr, arguments,
                                         nullptr),
                          "launch a compiled unit");
  MELD_CUDA_RETURN_NOT_OK(cuCtxSynchronize(), "finish a launch");

  int64_t written = 0;
  MELD_CUDA_RETURN_NOT_OK(cuMemcpyDtoH(&written, writtenRows.get(), sizeof(written)),
                          "read back how many rows were written");
  return written;
}

/// Copies the results back: the first `rows` rows of every column, or all
/// of every buffer when `rows` is nothing.
///
/// A unit that does not group claims its output rows from index zero
/// upwards, so the rows it reports are a prefix of each buffer and the
/// rest of the reservation holds nothing that will be read. The rest is
/// most of it — the reservation is a row per lane where the unit
/// aggregates, and the lanes that met a row are few once a filter has
/// been through — so the prefix is what comes back.
///
/// A table's groups are scattered over its slots instead, and which ones
/// hold a group is not known until the claims are here, so a unit that
/// groups has all of its buffers copied.
arrow::Status outputsToHost(LaunchOutputs &outputs, std::optional<int64_t> effectivelyWrittenRows) {
  for (auto [data, device] : llvm::zip_equal(outputs.host, outputs.device.columns)) {
    arrow::Buffer &values = *data->buffers[1];
    int64_t valueBytes = effectivelyWrittenRows
                             ? valuesBytesFor(*data->type, *effectivelyWrittenRows)
                             : values.size();
    if (valueBytes > 0) {
      MELD_CUDA_RETURN_NOT_OK(cuMemcpyDtoH(values.mutable_data(), device.values.get(), valueBytes),
                              "read back a column");
    }
    if (!device.hasValidity)
      continue;

    // The bits past the rows a unit reported are left as they arrived,
    // which is cleared, because the rows they belong to were never
    // claimed and so were never written.
    arrow::Buffer &validity = *data->buffers[0];
    int64_t validityBytes = effectivelyWrittenRows
                                ? arrow::bit_util::BytesForBits(*effectivelyWrittenRows)
                                : validity.size();
    if (validityBytes > 0) {
      MELD_CUDA_RETURN_NOT_OK(
          cuMemcpyDtoH(validity.mutable_data(), device.validity.get(), validityBytes),
          "read back a column's validity");
    }
  }
  return arrow::Status::OK();
}

/// Squeezes the groups the launch left over the slots of `outputs` down to
/// the front of its columns, and answers how many groups there were.
///
/// This is the runtime's own compaction, run on the host over the buffers
/// that came back. It cannot run on the device: a group's new home can be
/// a slot that another group has not been read out of yet, so nothing may
/// be walking the table while it happens, and a launch's lanes all run the
/// same code — there is nowhere in a kernel for work that happens once.
arrow::Result<int64_t> compactGroups(LaunchOutputs &outputs, const DeviceGroupTable &table,
                                     GroupShape groups) {
  std::vector<MeldSlotClaim> claims(table.slots);
  MELD_CUDA_RETURN_NOT_OK(cuMemcpyDtoH(claims.data(), table.claims.get(),
                                       static_cast<int64_t>(claims.size() * sizeof(MeldSlotClaim))),
                          "read back which slots hold a group");

  // A slot a launch took says so in a word of its own, which is what it
  // takes to claim one with a single atomic. Nothing here shares anything
  // with anybody, so the same table is read the way the host reads its
  // own: one bit per slot.
  std::vector<uint8_t> claimed(static_cast<size_t>((table.slots + 7) / 8), 0);
  meld_group_claims_from_launch(claimed.data(), claims.data(), table.slots);

  llvm::SmallVector<MeldColumn> columns;
  for (auto [data, width] : llvm::zip_equal(outputs.host, table.widths)) {
    columns.push_back(MeldColumn{data->buffers[1]->mutable_data(),
                                 data->buffers[0] ? data->buffers[0]->mutable_data() : nullptr,
                                 width});
  }

  return compactGroupTable({columns.data(), static_cast<int32_t>(columns.size()), groups.keyColumns,
                            claimed.data(), table.slots});
}

/// Makes Arrow arrays of the first `rows` rows of what came back.
std::shared_ptr<arrow::RecordBatch> toRecordBatch(LaunchOutputs &outputs, int64_t rows,
                                                  const std::shared_ptr<arrow::Schema> &schema) {
  arrow::ArrayVector arrays;
  for (std::shared_ptr<arrow::ArrayData> &data : outputs.host) {
    data->length = rows;
    data->null_count = arrow::kUnknownNullCount;
    arrays.push_back(arrow::MakeArray(data));
  }
  return arrow::RecordBatch::Make(schema, rows, std::move(arrays));
}

/// Assembles `ptx` for the card the current context is on and answers the
/// image the driver made of it, which is what a module is loaded from.
arrow::Result<std::string> linkForDevice(const std::string &ptx) {
  // A plan does not arrive alone: what it calls rather than carries is
  // Meld's runtime, compiled for the device at build time and linked
  // against it here. The driver's own linker does it, so both sides stay
  // PTX until the card they will run on is known, which is now.
  const char *runtime = deviceRuntimePtx();

  // Room for the driver to say why, which it will not otherwise: a link
  // that cannot resolve a call reports a plain error code and keeps the
  // name of the symbol to itself.
  std::string errors(4096, '\0');
  CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void *values[] = {errors.data(), reinterpret_cast<void *>(errors.size())};

  CUlinkState link = nullptr;
  MELD_CUDA_RETURN_NOT_OK(cuLinkCreate(std::size(options), options, values, &link),
                          "start linking a plan");
  auto closeLink = llvm::make_scope_exit([&] { cuLinkDestroy(link); });

  auto add = [&](const char *image, const char *name) {
    // The driver reads the image but does not take it, and everything
    // handed over here outlives the link below.
    return check(cuLinkAddData(link, CU_JIT_INPUT_PTX, const_cast<char *>(image),
                               std::strlen(image) + 1, name, 0, nullptr, nullptr),
                 name);
  };

  ARROW_RETURN_NOT_OK(add(ptx.c_str(), "add the compiled plan"));
  if (runtime)
    ARROW_RETURN_NOT_OK(add(runtime, "add Meld's runtime"));

  void *cubin = nullptr;
  size_t cubinBytes = 0;
  if (CUresult completed = cuLinkComplete(link, &cubin, &cubinBytes); completed != CUDA_SUCCESS)
    return arrow::Status::ExecutionError("could not link a plan for the GPU: ", errors.c_str());

  // The link owns what it answers with until it is destroyed, which is on
  // the way out of here, so the image is taken rather than pointed at.
  return std::string(static_cast<const char *>(cubin), cubinBytes);
}

/// The key is PTX combined with the card itself (not the kind of card).
struct CubinCache {
  std::mutex mutex;
  llvm::StringMap<std::string> byPtx;
};

llvm::ManagedStatic<CubinCache> assembledImages;

} // namespace

//===----------------------------------------------------------------------===//
// LaunchShape
//===----------------------------------------------------------------------===//

GpuLaunchShape GpuLaunchShape::resolve(int64_t rows) const {
  GpuLaunchShape resolved = *this;

  // 256 is the usual compromise: enough lanes in a block to hide memory
  // latency, few enough that a card can hold several blocks at once.
  if (resolved.blockSize == 0)
    resolved.blockSize = 256;

  if (resolved.gridSize == 0) {
    // Enough blocks to give every row a lane, but no more than a card can
    // usefully be given at once; past that the grid-stride loop in the
    // kernel takes over and each lane does several rows.
    int64_t blocks = (std::max<int64_t>(rows, 1) + resolved.blockSize - 1) / resolved.blockSize;
    resolved.gridSize = static_cast<unsigned>(std::clamp<int64_t>(blocks, 1, 1024));
  }
  return resolved;
}

//===----------------------------------------------------------------------===//
// State
//
// What a card and a launch on it hold. Both are here, ahead of either's
// methods, because each knows the other: a launch is prepared by a device,
// and running it reaches for the module that device loaded.
//===----------------------------------------------------------------------===//

struct CudaDevice::State {
  CUdevice device = 0;
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  int major = 0;
  int minor = 0;

  /// Which card this is, as the driver names it: the UUID, which tells one
  /// card from another of the very same model and a MIG instance from the
  /// GPU it was carved out of. An ordinal would not: what device zero is
  /// depends on what the process was allowed to see.
  std::string uuid;
};

struct CudaLaunchExecutor::State {
  /// The card the buffers are on, which is also where the kernel that
  /// reads them is loaded. A launch is prepared and run within one run of
  /// a plan, and the plan holds the device for all of it.
  CudaDevice *device = nullptr;

  std::shared_ptr<arrow::Schema> outputSchema;

  /// The rows there is room for, which is the table's slots when the unit
  /// groups.
  int64_t capacity = 0;
  GroupShape groups;

  DeviceFragments inputs;
  LaunchOutputs outputs;

  /// The table over the output buffers, when the unit groups.
  DeviceGroupTable table;
};

//===----------------------------------------------------------------------===//
// CudaDevice
//===----------------------------------------------------------------------===//

CudaDevice::CudaDevice(std::unique_ptr<State> state) : state(std::move(state)) {}

CudaDevice::~CudaDevice() {
  if (state->module)
    cuModuleUnload(state->module);
  if (state->context)
    cuDevicePrimaryCtxRelease(state->device);
}

arrow::Result<std::unique_ptr<CudaDevice>> CudaDevice::open() {
  MELD_CUDA_RETURN_NOT_OK(cuInit(0), "reach the driver");

  int count = 0;
  MELD_CUDA_RETURN_NOT_OK(cuDeviceGetCount(&count), "count the GPUs");
  if (count == 0)
    return arrow::Status::ExecutionError("this machine has no GPU");

  auto state = std::make_unique<State>();
  MELD_CUDA_RETURN_NOT_OK(cuDeviceGet(&state->device, 0), "open a GPU");
  // The primary context, so that Meld shares one with anything else in the
  // process that talks to the same card, cuDF included.
  MELD_CUDA_RETURN_NOT_OK(cuDevicePrimaryCtxRetain(&state->context, state->device),
                          "make a context");
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(state->context), "use a context");
  MELD_CUDA_RETURN_NOT_OK(cuDeviceGetAttribute(&state->major,
                                               CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                               state->device),
                          "ask a GPU what it is");
  MELD_CUDA_RETURN_NOT_OK(cuDeviceGetAttribute(&state->minor,
                                               CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                               state->device),
                          "ask a GPU what it is");

  CUuuid uuid{};
  MELD_CUDA_RETURN_NOT_OK(cuDeviceGetUuid(&uuid, state->device), "ask a GPU which one it is");
  state->uuid = llvm::toHex(StringRef(uuid.bytes, sizeof(uuid.bytes)));

  return std::unique_ptr<CudaDevice>(new CudaDevice(std::move(state)));
}

std::string CudaDevice::architecture() const {
  return "sm_" + std::to_string(state->major) + std::to_string(state->minor);
}

arrow::Status CudaDevice::load(const std::string &ptx) {
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(state->context), "use a context");

  // Assembling PTX for a card is the long half of loading a plan onto it, cache it.
  std::string key = state->uuid + "\n" + ptx;

  std::optional<std::string> cubin;
  {
    std::lock_guard<std::mutex> held(assembledImages->mutex);
    auto cached = assembledImages->byPtx.find(key);
    if (cached != assembledImages->byPtx.end())
      cubin = cached->second;
  }

  if (!cubin) {
    ARROW_ASSIGN_OR_RAISE(cubin, linkForDevice(ptx));
    std::lock_guard<std::mutex> held(assembledImages->mutex);
    assembledImages->byPtx.try_emplace(key, *cubin);
  }

  MELD_CUDA_RETURN_NOT_OK(cuModuleLoadData(&state->module, cubin->data()),
                          "load the compiled plan");
  return arrow::Status::OK();
}

arrow::Result<CudaLaunchExecutor>
CudaDevice::prepareInputAndOutput(ArrayRef<std::shared_ptr<arrow::RecordBatch>> fragments,
                                  const std::shared_ptr<arrow::Schema> &outputSchema,
                                  int64_t outputCapacity, GroupShape groups) {
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(state->context), "use a context");

  auto prepared = std::make_unique<CudaLaunchExecutor::State>();
  prepared->device = this;
  prepared->outputSchema = outputSchema;
  prepared->capacity = outputCapacity;
  prepared->groups = groups;

  // The launch holds both sides of the copy until its answer has been read
  // back, which is what keeps the device memory it works over.
  ARROW_ASSIGN_OR_RAISE(prepared->inputs, inputsToDevice(fragments));
  ARROW_ASSIGN_OR_RAISE(prepared->outputs, allocateOutputs(*outputSchema, outputCapacity));
  if (groups.groups()) {
    ARROW_ASSIGN_OR_RAISE(prepared->table, groupTableToDevice(*outputSchema, prepared->outputs,
                                                              groups, outputCapacity));
  }

  return CudaLaunchExecutor(std::move(prepared));
}

//===----------------------------------------------------------------------===//
// CudaLaunchExecutor
//===----------------------------------------------------------------------===//

CudaLaunchExecutor::CudaLaunchExecutor(std::unique_ptr<State> state) : state(std::move(state)) {}

CudaLaunchExecutor::CudaLaunchExecutor(CudaLaunchExecutor &&) noexcept = default;

CudaLaunchExecutor &CudaLaunchExecutor::operator=(CudaLaunchExecutor &&) noexcept = default;

CudaLaunchExecutor::~CudaLaunchExecutor() = default;

arrow::Result<std::shared_ptr<arrow::RecordBatch>> CudaLaunchExecutor::run(StringRef kernel,
                                                                           GpuLaunchShape shape) {
  const CudaDevice::State &card = *state->device->state;
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(card.context), "use a context");

  CUfunction function = nullptr;
  MELD_CUDA_RETURN_NOT_OK(cuModuleGetFunction(&function, card.module, kernel.str().c_str()),
                          "find a compiled unit");

  ARROW_ASSIGN_OR_RAISE(int64_t written,
                        launch(function, state->inputs, state->outputs.device, shape));
  if (!state->groups.groups() && written > state->capacity)
    return arrow::Status::ExecutionError("a compiled unit wrote ", written, " rows into room for ",
                                         state->capacity);

  // A unit that groups says nothing about how many rows it wrote, and
  // where they are is what the claims answer once they are back here, so
  // there is no prefix to copy and all of its buffers come over. The
  // check above is what makes the prefix fit for every other unit.
  std::optional<int64_t> effectivelyWrittenRows;
  if (!state->groups.groups())
    effectivelyWrittenRows = written;
  ARROW_RETURN_NOT_OK(outputsToHost(state->outputs, effectivelyWrittenRows));

  // A unit that groups leaves each group where its keys hashed to and says
  // nothing about how many it met: the table is what answers that, and
  // only once it is back here.
  if (state->groups.groups()) {
    ARROW_ASSIGN_OR_RAISE(written, compactGroups(state->outputs, state->table, state->groups));
  }

  return toRecordBatch(state->outputs, written, state->outputSchema);
}

#endif // MELD_ENABLE_CUDA
