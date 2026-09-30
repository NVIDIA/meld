//===- CudaDevice.cpp - Running compiled units on a GPU --------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/CudaDevice.h"

#if MELD_ENABLE_CUDA

#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Runtime/DeviceRuntime.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"

#include <arrow/api.h>

#include <cuda.h>

#include <algorithm>
#include <cstring>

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

/// A device allocation, freed when it goes out of scope. A chunk's worth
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
    MELD_CUDA_RETURN_NOT_OK(cuMemAlloc(&buffer.pointer, reservedFor(bytes)), "reserve memory");
    return buffer;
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

/// Copies a chunk's columns to the device.
arrow::Result<DeviceTable> inputsToDevice(const arrow::RecordBatch &chunk) {
  DeviceTable inputs;
  for (int column = 0; column < chunk.num_columns(); ++column) {
    // Arrow's own offset is not passed on, so an array that does not start
    // at row zero is compacted first, exactly as on the CPU.
    std::shared_ptr<arrow::Array> array = chunk.column(column);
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

/// Reserves room for `capacity` rows of `schema` on the device and on the
/// host.
arrow::Result<LaunchOutputs> allocateOutputs(const arrow::Schema &schema, int64_t capacity) {
  LaunchOutputs outputs;
  for (const std::shared_ptr<arrow::Field> &field : schema.fields()) {
    std::shared_ptr<arrow::Buffer> values;
    if (field->type()->id() == arrow::Type::BOOL) {
      ARROW_ASSIGN_OR_RAISE(values, arrow::AllocateEmptyBitmap(capacity));
    } else {
      const auto &fixedWidth = static_cast<const arrow::FixedWidthType &>(*field->type());
      ARROW_ASSIGN_OR_RAISE(values, arrow::AllocateBuffer(arrow::bit_util::BytesForBits(
                                        static_cast<int64_t>(fixedWidth.bit_width()) * capacity)));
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

/// Runs `function` over `rows` rows of `inputs` and answers how many rows
/// it wrote into `outputs`.
arrow::Result<int64_t> launch(CUfunction function, int64_t rows, const DeviceTable &inputs,
                              const DeviceTable &outputs, LaunchShape shape) {
  // The tables themselves are arrays of pointers, and a unit reads them
  // the same way it reads anything else, so they have to be on the device
  // too.
  ARROW_ASSIGN_OR_RAISE(DeviceBuffer inputTable,
                        DeviceBuffer::copyOf(inputs.pointers.data(), inputs.pointerBytes()));
  ARROW_ASSIGN_OR_RAISE(DeviceBuffer outputTable,
                        DeviceBuffer::copyOf(outputs.pointers.data(), outputs.pointerBytes()));
  ARROW_ASSIGN_OR_RAISE(DeviceBuffer writtenRows, DeviceBuffer::zeroed(sizeof(int64_t)));

  // The lanes work out their own rows from here, so what the kernel is
  // told is the whole range: start at nothing, step by one lane.
  int64_t start = 0;
  int64_t stride = 1;
  CUdeviceptr inputTablePointer = inputTable.get();
  CUdeviceptr outputTablePointer = outputTable.get();
  CUdeviceptr writtenRowsPointer = writtenRows.get();
  void *arguments[] = {
      &start, &stride, &rows, &inputTablePointer, &outputTablePointer, &writtenRowsPointer};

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

/// Copies the results back and makes Arrow arrays of the `written` rows a
/// launch left in them.
arrow::Result<std::shared_ptr<arrow::RecordBatch>>
outputsToHost(LaunchOutputs &outputs, int64_t written,
              const std::shared_ptr<arrow::Schema> &schema) {
  arrow::ArrayVector arrays;
  for (auto [data, device] : llvm::zip_equal(outputs.host, outputs.device.columns)) {
    MELD_CUDA_RETURN_NOT_OK(cuMemcpyDtoH(data->buffers[1]->mutable_data(), device.values.get(),
                                         data->buffers[1]->size()),
                            "read back a column");
    if (device.hasValidity) {
      MELD_CUDA_RETURN_NOT_OK(cuMemcpyDtoH(data->buffers[0]->mutable_data(), device.validity.get(),
                                           data->buffers[0]->size()),
                              "read back a column's validity");
    }
    data->length = written;
    data->null_count = arrow::kUnknownNullCount;
    arrays.push_back(arrow::MakeArray(data));
  }

  return arrow::RecordBatch::Make(schema, written, std::move(arrays));
}

} // namespace

//===----------------------------------------------------------------------===//
// LaunchShape
//===----------------------------------------------------------------------===//

LaunchShape LaunchShape::resolve(int64_t rows) const {
  LaunchShape resolved = *this;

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
// CudaDevice
//===----------------------------------------------------------------------===//

struct CudaDevice::State {
  CUdevice device = 0;
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  int major = 0;
  int minor = 0;
};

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

  return std::unique_ptr<CudaDevice>(new CudaDevice(std::move(state)));
}

std::string CudaDevice::architecture() const {
  return "sm_" + std::to_string(state->major) + std::to_string(state->minor);
}

arrow::Status CudaDevice::load(const std::string &ptx) {
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(state->context), "use a context");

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

  MELD_CUDA_RETURN_NOT_OK(cuModuleLoadData(&state->module, cubin), "load the compiled plan");
  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::RecordBatch>>
CudaDevice::run(StringRef kernel, const arrow::RecordBatch &chunk,
                const std::shared_ptr<arrow::Schema> &outputSchema, int64_t outputCapacity,
                LaunchShape shape) {
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(state->context), "use a context");

  CUfunction function = nullptr;
  MELD_CUDA_RETURN_NOT_OK(cuModuleGetFunction(&function, state->module, kernel.str().c_str()),
                          "find a compiled unit");

  // A copy in and a copy out, because Arrow's buffers are the host's. Both
  // sides stay alive until the results have been read back, which is what
  // holds the device memory the launch works over.
  ARROW_ASSIGN_OR_RAISE(DeviceTable inputs, inputsToDevice(chunk));
  ARROW_ASSIGN_OR_RAISE(LaunchOutputs outputs, allocateOutputs(*outputSchema, outputCapacity));

  ARROW_ASSIGN_OR_RAISE(int64_t written,
                        launch(function, chunk.num_rows(), inputs, outputs.device, shape));
  if (written > outputCapacity)
    return arrow::Status::ExecutionError("a compiled unit wrote ", written, " rows into room for ",
                                         outputCapacity);

  return outputsToHost(outputs, written, outputSchema);
}

#endif // MELD_ENABLE_CUDA
