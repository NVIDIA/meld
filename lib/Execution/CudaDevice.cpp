//===- CudaDevice.cpp - Running compiled units on a GPU --------*- C++ -*-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "meld/Execution/CudaDevice.h"

#if MELD_ENABLE_CUDA

#include "DeviceKernels.h"
#include "HashGroupTable.h"

#include "meld/Execution/BuildSideTable.h"
#include "meld/Execution/DeviceMemory.h"
#include "meld/Execution/DeviceRunner.h"
#include "meld/Execution/ExecutionUnitABI.h"
#include "meld/Execution/FragmentCache.h"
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
#if MELD_ENABLE_NVJITLINK
#include <nvJitLink.h>
#endif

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

/// Lets go of the column kept longest without being asked for by the card
/// whose context is this thread's, passing over the ones a launch still
/// holds, and says whether there was one. Defined below, with what the
/// cards hold; declared here because a reservation that finds no room is
/// the first thing that wants it.
bool dropAResidentColumn();

/// What `bytes` of device memory actually takes: rounded up, and never
/// nothing. A zero-length column is still a column and a launch still wants
/// a pointer for it; and a bitmap is written a 32-bit word at a time,
/// because that is the smallest a card will write atomically, so the last
/// few rows of one can reach past where their bits end.
///
/// Said out here because a cache of these counts what was taken against its
/// budget rather than what was asked for.
int64_t reservedFor(int64_t bytes) { return (std::max<int64_t>(bytes, 1) + 7) / 8 * 8; }

/// Room for `bytes` on the device, holding whatever was there before.
arrow::Result<CUdeviceptr> reserveOnDevice(int64_t bytes) {
  CUdeviceptr pointer = 0;
  int64_t reserved = reservedFor(bytes);
  CUresult allocated = cuMemAlloc(&pointer, reserved);
  while (allocated == CUDA_ERROR_OUT_OF_MEMORY && dropAResidentColumn())
    allocated = cuMemAlloc(&pointer, reserved);
  if (allocated == CUDA_SUCCESS)
    return pointer;

  // The driver does not say how much was free, and an extra round trip
  // costs nothing on an error path.
  size_t free = 0;
  size_t total = 0;
  if (allocated != CUDA_ERROR_OUT_OF_MEMORY || cuMemGetInfo(&free, &total) != CUDA_SUCCESS)
    return check(allocated, "reserve memory");
  return arrow::Status::OutOfMemory("could not reserve ", reserved, " bytes on the GPU: ", free,
                                    " of ", total, " bytes are free");
}

} // namespace

//===----------------------------------------------------------------------===//
// Memory on the card
//===----------------------------------------------------------------------===//

DeviceMemory::~DeviceMemory() {
  if (address_)
    allocator_->deallocate(reinterpret_cast<void *>(address_), reserved_, nullptr);
}

DeviceMemory::DeviceMemory(DeviceMemory &&other) noexcept
    : address_(std::exchange(other.address_, 0)), reserved_(std::exchange(other.reserved_, 0)),
      allocator_(std::exchange(other.allocator_, nullptr)) {}

DeviceMemory &DeviceMemory::operator=(DeviceMemory &&other) noexcept {
  std::swap(address_, other.address_);
  std::swap(reserved_, other.reserved_);
  std::swap(allocator_, other.allocator_);
  return *this;
}

arrow::Result<DeviceMemory> DeviceMemory::reserve(int64_t bytes, DeviceAllocator &allocator) {
  DeviceMemory memory;
  memory.reserved_ = reservedFor(bytes);
  ARROW_ASSIGN_OR_RAISE(void *pointer, allocator.allocate(memory.reserved_, nullptr));
  memory.address_ = reinterpret_cast<uint64_t>(pointer);
  memory.allocator_ = &allocator;
  return memory;
}

/// Cleared, because a unit only ever sets bits in a bitmap and an unset
/// validity bit reads as NULL, which is what an unwritten row is. The whole
/// reservation is cleared, padding included, so that a word-wide write to
/// the last few bits of a bitmap reads nothing undefined.
arrow::Result<DeviceMemory> DeviceMemory::zeroed(int64_t bytes, DeviceAllocator &allocator) {
  ARROW_ASSIGN_OR_RAISE(DeviceMemory memory, reserve(bytes, allocator));
  ARROW_RETURN_NOT_OK(deviceRunner().clear(reinterpret_cast<void *>(memory.address_),
                                           memory.reserved_, /*stream=*/nullptr));
  ARROW_RETURN_NOT_OK(deviceRunner().wait(/*stream=*/nullptr));
  return memory;
}

arrow::Result<DeviceMemory> DeviceMemory::copyOf(const void *host, int64_t bytes,
                                                 DeviceAllocator &allocator) {
  ARROW_ASSIGN_OR_RAISE(DeviceMemory memory, reserve(bytes, allocator));
  if (bytes > 0)
    MELD_CUDA_RETURN_NOT_OK(cuMemcpyHtoD(memory.address_, host, bytes), "copy a buffer to");
  return memory;
}

arrow::Status DeviceMemory::readInto(void *host, int64_t bytes) const {
  if (bytes <= 0)
    return arrow::Status::OK();
  return check(cuMemcpyDtoH(host, address_, bytes), "read a buffer back from");
}

namespace {

/// The buffers of one column as they sit on the device.
///
/// Held rather than owned outright, because an input column has two
/// holders: the launch reading it, and the card's cache keeping it for the
/// next one. Either may let go first, and the allocation goes when the
/// last of them does. A column the caller put on the card is the caller's,
/// and held for as long as the launch reads it.
struct CardColumn {
  DataBuffer values;
  /// Absent where the column has no NULLs.
  DataBuffer validity;
};

/// A host buffer a copy on a card was made from: what owns it, and which of
/// its bytes were copied.
struct HostBufferKey {
  std::shared_ptr<const void> owner;
  const void *data = nullptr;
  int64_t bytes = 0;

  bool operator==(const HostBufferKey &other) const {
    return owner == other.owner && data == other.data && bytes == other.bytes;
  }
};

struct HashHostBuffer {
  size_t operator()(const HostBufferKey &key) const {
    return llvm::hash_combine(key.owner.get(), key.data, key.bytes);
  }
};

/// What one card is holding, by the host buffer each copy was made from.
///
/// The buffer is the key because it is the question: a column read again
/// by a later query is the same buffer, and any other column is another
/// one. It is held and not merely pointed at, since the address of a freed
/// buffer is an address the next one may be given, and a cache that
/// answered for that would answer with the wrong column. The price is
/// that a column kept on the card keeps the bytes it was copied from
/// alive too.
///
/// The context is retained here as well as by whatever `CudaDevice` is
/// using the card, because the memory outlives that device: letting go of
/// the last reference to a card's primary context frees everything
/// reserved in it, which would leave this handing out freed addresses. It
/// is released when the process shuts its statics down, while it can
/// still talk to the driver.
struct CardResidency {
  CUdevice card = 0;
  CUcontext context = nullptr;
  LruCache<HostBufferKey, DeviceMemory, HashHostBuffer> columns;

  CardResidency(CUdevice card, int64_t budget) : card(card), columns(budget) {}

  ~CardResidency() {
    if (!context)
      return;
    // The driver frees an allocation in the context it was made in, so
    // that context has to be this thread's before any of this is dropped.
    cuCtxSetCurrent(context);
    columns.clear();
    cuDevicePrimaryCtxRelease(card);
  }
};

/// Every card's cache, and the budget to give one that has not been asked
/// for anything yet.
struct DeviceResidency {
  std::mutex mutex;
  llvm::StringMap<std::unique_ptr<CardResidency>> byCard;
  std::optional<int64_t> budget;
};

llvm::ManagedStatic<DeviceResidency> residentColumns;

/// The cache of the card `uuid` names, started if nothing has been asked
/// of that card yet. The card's context has to be this thread's already,
/// which is what the caller has just done.
arrow::Result<CardResidency *> residencyOf(StringRef uuid, CUdevice card) {
  std::lock_guard<std::mutex> held(residentColumns->mutex);
  auto found = residentColumns->byCard.find(uuid);
  if (found != residentColumns->byCard.end())
    return found->second.get();

  int64_t budget = 0;
  if (residentColumns->budget) {
    budget = *residentColumns->budget;
  } else {
    // Nearly all of what is free, because the figure is a ceiling and
    // not a reservation: a launch that cannot get its buffers takes back
    // whatever it needs of this, a column at a time. The last tenth is
    // for everything that cannot ask — another process on the card, and
    // the driver's own per-allocation overhead, which is in none of the
    // sizes here.
    size_t free = 0;
    size_t total = 0;
    MELD_CUDA_RETURN_NOT_OK(cuMemGetInfo(&free, &total), "ask a GPU what it has free");
    budget = static_cast<int64_t>(free / 10 * 9);
  }

  auto started = std::make_unique<CardResidency>(card, budget);
  MELD_CUDA_RETURN_NOT_OK(cuDevicePrimaryCtxRetain(&started->context, card),
                          "keep a context for what a GPU holds");
  return residentColumns->byCard.try_emplace(uuid, std::move(started)).first->second.get();
}

/// The card whose context is this thread's, or nothing when this thread is
/// not on one. An allocation knows which context it is in rather than
/// which card it is reserving on, which is the same thing said another
/// way. Called with the registry's lock held.
CardResidency *residencyHere() {
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
    return nullptr;
  for (auto &card : residentColumns->byCard)
    if (card.second->context == current)
      return card.second.get();
  return nullptr;
}

/// Runs `overCard` over what every card is holding, with that card's
/// context made this thread's for the length of it and put back after.
///
/// The driver frees an allocation in the context it was reserved in, and
/// what calls this is not a launch but whoever is setting a budget or
/// clearing one, on a thread that may be busy with another card. Called
/// with the registry's lock held.
template <typename OverCard> void acrossCards(OverCard overCard) {
  // Nothing to set a context for, and no driver to ask for one either,
  // until Meld has opened a card.
  if (residentColumns->byCard.empty())
    return;

  CUcontext previous = nullptr;
  cuCtxGetCurrent(&previous);
  auto restore = llvm::make_scope_exit([&] { cuCtxSetCurrent(previous); });

  for (auto &card : residentColumns->byCard) {
    cuCtxSetCurrent(card.second->context);
    overCard(*card.second);
  }
}

bool dropAResidentColumn() {
  std::lock_guard<std::mutex> held(residentColumns->mutex);
  CardResidency *card = residencyHere();
  // The card's context is already this thread's, since it is what the
  // reservation that wants the room was being made in.
  return card && card->columns.dropOldest();
}

/// One table on the device: its columns, and the array of pointers a unit
/// is handed to reach them. A column with no validity bitmap contributes a
/// null pointer, which is how a unit reads "nothing here is NULL".
struct DeviceTable {
  DeviceTable() = default;
  DeviceTable(const DeviceTable &) = delete;
  DeviceTable &operator=(const DeviceTable &) = delete;

  /// Moving one is taking over what it holds, which cannot fail. Said
  /// outright because a launch holds a table per fragment in a vector, and
  /// a vector that cannot be sure a move is safe copies instead — which
  /// would hand two tables the one set of output buffers.
  DeviceTable(DeviceTable &&) noexcept = default;
  DeviceTable &operator=(DeviceTable &&) noexcept = default;

  std::vector<CardColumn> columns;
  llvm::SmallVector<CUdeviceptr> pointers;

  /// Encoded columns' channel buffers, which follow the last column's pair.
  std::vector<DataBuffer> channels;

  void add(CardColumn column) {
    pointers.push_back(reinterpret_cast<CUdeviceptr>(column.values.data));
    pointers.push_back(reinterpret_cast<CUdeviceptr>(column.validity.data));
    columns.push_back(std::move(column));
  }

  void addChannels() {
    for (const auto &channel : channels)
      pointers.push_back(reinterpret_cast<CUdeviceptr>(channel.data));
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
  std::vector<DeviceMemory> columnTables;

  DeviceMemory inputs;
  DeviceMemory inputRows;

  /// How many of the fragments each of the unit's inputs was given, which
  /// is what tells one input's run of them from the next's.
  DeviceMemory fragmentCounts;
};

/// The card's copy of `buffer`, taken from what it is already holding or
/// made and left there; `buffer` itself where it is on the card already.
///
/// Only memory of Meld's own is left there: the card keeps what it holds
/// past the run, and a caller's allocator need not last that long.
arrow::Result<DataBuffer> columnToDevice(CardResidency &card, const DataBuffer &buffer,
                                         DeviceAllocator &allocator) {
  if (!buffer.present() || buffer.onDevice())
    return buffer;
  if (&allocator != &defaultDeviceAllocator()) {
    ARROW_ASSIGN_OR_RAISE(DeviceMemory copied,
                          DeviceMemory::copyOf(buffer.data, buffer.bytes, allocator));
    auto held = std::make_shared<DeviceMemory>(std::move(copied));
    return DataBuffer::device(reinterpret_cast<const void *>(held->address()), buffer.bytes, held);
  }
  ARROW_ASSIGN_OR_RAISE(
      std::shared_ptr<DeviceMemory> copy,
      card.columns.lookupOrMake(
          HostBufferKey{buffer.owner, buffer.data, buffer.bytes},
          [&]() -> arrow::Result<CacheEntry<DeviceMemory>> {
            ARROW_ASSIGN_OR_RAISE(DeviceMemory copied,
                                  DeviceMemory::copyOf(buffer.data, buffer.bytes));
            return CacheEntry<DeviceMemory>{std::make_shared<DeviceMemory>(std::move(copied)),
                                            reservedFor(buffer.bytes)};
          }));
  return DataBuffer::device(reinterpret_cast<const void *>(copy->address()), buffer.bytes, copy);
}

/// Puts one fragment's columns on the device, copying over whatever the
/// card has not got.
arrow::Result<DeviceTable> fragmentToDevice(const Fragment &fragment, CardResidency &card,
                                            DeviceAllocator &allocator) {
  DeviceTable inputs;
  for (const FragmentColumn &column : fragment.columns) {
    CardColumn copied;
    for (const DataBuffer &channel : column.channels) {
      ARROW_ASSIGN_OR_RAISE(DataBuffer onCard, columnToDevice(card, channel, allocator));
      inputs.channels.push_back(std::move(onCard));
    }
    if (column.values.present()) {
      ARROW_ASSIGN_OR_RAISE(copied.values, columnToDevice(card, column.values, allocator));
    } else if (column.channels.empty()) {
      // Nothing to copy and no buffer to find a copy by, so this one is
      // the launch's own: a column of no values is still a column, and a
      // launch still wants a pointer for it.
      ARROW_ASSIGN_OR_RAISE(DeviceMemory empty, DeviceMemory::zeroed(0, allocator));
      auto held = std::make_shared<DeviceMemory>(std::move(empty));
      copied.values = DataBuffer::device(reinterpret_cast<const void *>(held->address()), 0, held);
    }
    // A fragment leaves the bitmap out when nothing is NULL.
    ARROW_ASSIGN_OR_RAISE(copied.validity, columnToDevice(card, column.validity, allocator));
    inputs.add(std::move(copied));
  }
  inputs.addChannels();
  return inputs;
}

/// Puts every fragment of a launch on the device, along with the two
/// arrays that say where each one's columns are and how far they run.
arrow::Result<DeviceFragments> inputsToDevice(ArrayRef<const Fragment *> fragments,
                                              ArrayRef<int64_t> fragmentCounts, CardResidency &card,
                                              DeviceAllocator &allocator) {
  DeviceFragments copied;

  llvm::SmallVector<CUdeviceptr> columnTablePointers;
  llvm::SmallVector<int64_t> rows;
  for (const auto &fragment : fragments) {
    ARROW_ASSIGN_OR_RAISE(DeviceTable table, fragmentToDevice(*fragment, card, allocator));
    ARROW_ASSIGN_OR_RAISE(
        DeviceMemory columnTable,
        DeviceMemory::copyOf(table.pointers.data(), table.pointerBytes(), allocator));

    columnTablePointers.push_back(columnTable.address());
    rows.push_back(fragment->rows);
    copied.tables.push_back(std::move(table));
    copied.columnTables.push_back(std::move(columnTable));
  }

  ARROW_ASSIGN_OR_RAISE(
      copied.inputs,
      DeviceMemory::copyOf(columnTablePointers.data(),
                           static_cast<int64_t>(columnTablePointers.size() * sizeof(CUdeviceptr)),
                           allocator));
  ARROW_ASSIGN_OR_RAISE(copied.inputRows,
                        DeviceMemory::copyOf(rows.data(),
                                             static_cast<int64_t>(rows.size() * sizeof(int64_t)),
                                             allocator));
  ARROW_ASSIGN_OR_RAISE(
      copied.fragmentCounts,
      DeviceMemory::copyOf(fragmentCounts.data(),
                           static_cast<int64_t>(fragmentCounts.size() * sizeof(int64_t)),
                           allocator));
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

/// `bytes` of cleared device memory, which nothing but its holders keeps.
arrow::Result<DataBuffer> zeroedOnCard(int64_t bytes, DeviceAllocator &allocator) {
  ARROW_ASSIGN_OR_RAISE(DeviceMemory room, DeviceMemory::zeroed(bytes, allocator));
  auto held = std::make_shared<DeviceMemory>(std::move(room));
  return DataBuffer::device(reinterpret_cast<const void *>(held->address()), bytes, held);
}

/// Reserves room for `capacity` rows of `schema` on the device and on the
/// host.
arrow::Result<LaunchOutputs> allocateOutputs(const arrow::Schema &schema, int64_t capacity,
                                             DeviceAllocator &allocator) {
  LaunchOutputs outputs;
  for (const auto &answered : schema.fields()) {
    std::shared_ptr<arrow::Field> field = slotFieldOf(answered);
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

    // The launch's own, and not the cache's: these are where an answer is
    // written, and an answer is never one a card is already holding.
    CardColumn allocated;
    ARROW_ASSIGN_OR_RAISE(allocated.values, zeroedOnCard(values->size(), allocator));
    if (validity) {
      ARROW_ASSIGN_OR_RAISE(allocated.validity, zeroedOnCard(validity->size(), allocator));
    }

    outputs.device.add(std::move(allocated));
    outputs.host.push_back(
        arrow::ArrayData::Make(field->type(), capacity, {std::move(validity), std::move(values)}));
  }
  return outputs;
}

/// A hash table over a launch's output buffers on a card: the claims a
/// slot is taken with, the columns as the runtime reads them, and the
/// descriptor it finds them through. The values are the output buffers
/// themselves, which is why there is no room here for any.
class DeviceGroupTable : public GroupTableStorage {
public:
  /// A table of `slots` slots over `columns`, the output buffers as the
  /// card writes them, whose groups are read back out of `answer`. The
  /// claims arrive cleared, which reads as an empty table.
  static arrow::Result<std::unique_ptr<DeviceGroupTable>>
  over(ArrayRef<MeldColumn> columns, ArrayRef<std::shared_ptr<arrow::ArrayData>> answer,
       GroupShape groups, int64_t slots, DeviceAllocator &allocator);

  llvm::ArrayRef<void *> unitPointers() const override { return unitPointers_; }

  arrow::Result<int64_t> compact() override;

  std::optional<SlotClaims> claimsOnCard() const override {
    return SlotClaims{reinterpret_cast<const void *>(claims_.address()), slots_};
  }

private:
  DeviceGroupTable() = default;

  DeviceMemory claims_;
  DeviceMemory columns_;
  DeviceMemory descriptor_;
  int64_t slots_ = 0;
  GroupShape groups_;

  /// The columns the answer is assembled from, which are where the groups
  /// are squeezed down to once the card's claims are back here.
  std::vector<std::shared_ptr<arrow::ArrayData>> answer_;

  llvm::SmallVector<void *, 1> unitPointers_;
};

arrow::Result<std::unique_ptr<DeviceGroupTable>>
DeviceGroupTable::over(ArrayRef<MeldColumn> columns,
                       ArrayRef<std::shared_ptr<arrow::ArrayData>> answer, GroupShape groups,
                       int64_t slots, DeviceAllocator &allocator) {
  auto table = std::unique_ptr<DeviceGroupTable>(new DeviceGroupTable);
  table->slots_ = slots;
  table->groups_ = groups;
  table->answer_.assign(answer.begin(), answer.end());

  ARROW_ASSIGN_OR_RAISE(
      table->claims_,
      DeviceMemory::zeroed(slots * static_cast<int64_t>(sizeof(MeldSlotClaim)), allocator));
  int64_t columnBytes = static_cast<int64_t>(columns.size() * sizeof(MeldColumn));
  ARROW_ASSIGN_OR_RAISE(table->columns_,
                        DeviceMemory::copyOf(columns.data(), columnBytes, allocator));

  MeldGroupTable described{reinterpret_cast<const MeldColumn *>(table->columns_.address()),
                           static_cast<int32_t>(columns.size()),
                           groups.keyColumns,
                           reinterpret_cast<void *>(table->claims_.address()),
                           slots,
                           groups.probeSlots(slots)};
  ARROW_ASSIGN_OR_RAISE(table->descriptor_,
                        DeviceMemory::copyOf(&described, sizeof(described), allocator));
  table->unitPointers_.push_back(reinterpret_cast<void *>(table->descriptor_.address()));
  return table;
}

class DeviceHashTable : public GroupTableAllocator {
public:
  StringRef name() const override { return openAddressingGroupTableKind; }

  arrow::Result<std::unique_ptr<GroupTableSizing>>
  sizingFor(const GroupTableDemand &demand) const override {
    return std::make_unique<HashTableSizing>(demand);
  }

  arrow::Result<std::unique_ptr<GroupTableStorage>>
  allocate(ArrayRef<MeldColumn> columns, ArrayRef<std::shared_ptr<arrow::ArrayData>> answer,
           GroupShape groups, GroupKeyFields, int64_t slots,
           DeviceAllocator *deviceMemory) const override {
    ARROW_ASSIGN_OR_RAISE(std::unique_ptr<DeviceGroupTable> table,
                          DeviceGroupTable::over(columns, answer, groups, slots, *deviceMemory));
    return std::unique_ptr<GroupTableStorage>(std::move(table));
  }
};

/// The tables a launch pairs by key, on the device: each one's arrays and
/// descriptor, and the array of pointers a unit reaches them through.
struct DeviceJoinTables {
  std::vector<DeviceMemory> arrays;
  std::vector<DeviceMemory> descriptors;
  DeviceMemory pointers;
  bool any = false;
};

/// Puts every one of `joins` on the device, where it is not there already.
arrow::Result<DeviceJoinTables> joinTablesToDevice(ArrayRef<const BuildSideTable *> joins,
                                                   DeviceAllocator &allocator) {
  DeviceJoinTables copied;
  if (joins.empty())
    return copied;
  copied.any = true;

  llvm::SmallVector<CUdeviceptr> descriptorPointers;
  for (const BuildSideTable *built : joins) {
    const MeldJoinTable *join = &built->descriptor();
    if (built->onDevice()) {
      ARROW_ASSIGN_OR_RAISE(DeviceMemory descriptor,
                            DeviceMemory::copyOf(join, sizeof(*join), allocator));
      descriptorPointers.push_back(descriptor.address());
      copied.descriptors.push_back(std::move(descriptor));
      continue;
    }

    int64_t offsetBytes = (join->buckets + 1) * static_cast<int64_t>(sizeof(int64_t));
    int64_t idBytes = join->bucketOffsets[join->buckets] * static_cast<int64_t>(sizeof(int64_t));

    ARROW_ASSIGN_OR_RAISE(DeviceMemory offsets,
                          DeviceMemory::copyOf(join->bucketOffsets, offsetBytes, allocator));
    ARROW_ASSIGN_OR_RAISE(DeviceMemory rowIds,
                          DeviceMemory::copyOf(join->rowIds, idBytes, allocator));

    MeldJoinTable described = *join;
    described.bucketOffsets = reinterpret_cast<const int64_t *>(offsets.address());
    described.rowIds = reinterpret_cast<const int64_t *>(rowIds.address());
    ARROW_ASSIGN_OR_RAISE(DeviceMemory descriptor,
                          DeviceMemory::copyOf(&described, sizeof(described), allocator));

    descriptorPointers.push_back(descriptor.address());
    copied.arrays.push_back(std::move(offsets));
    copied.arrays.push_back(std::move(rowIds));
    copied.descriptors.push_back(std::move(descriptor));
  }

  ARROW_ASSIGN_OR_RAISE(
      copied.pointers,
      DeviceMemory::copyOf(descriptorPointers.data(),
                           static_cast<int64_t>(descriptorPointers.size() * sizeof(CUdeviceptr)),
                           allocator));
  return copied;
}

/// The two words a kernel answers with besides the buffers it filled in.
struct KernelAnswer {
  int64_t written = 0;
  MeldStatus status = meldStatusOk;
};

/// Runs `function` over every fragment of `inputs`, writing into
/// `outputs` and reading its literals from `literals`.
arrow::Result<KernelAnswer> launch(void *units, StringRef unit, const DeviceFragments &inputs,
                                   const DeviceJoinTables &joins, const DeviceTable &outputs,
                                   int64_t outputCapacity, GpuLaunchShape shape,
                                   ArrayRef<uint8_t> literals, DeviceAllocator &allocator) {
  // The output table is an array of pointers, and a unit reads it the same
  // way it reads anything else, so it has to be on the device too. The
  // input side is already there: its arrays were built as the fragments
  // were copied over.
  ARROW_ASSIGN_OR_RAISE(
      DeviceMemory outputTable,
      DeviceMemory::copyOf(outputs.pointers.data(), outputs.pointerBytes(), allocator));
  ARROW_ASSIGN_OR_RAISE(DeviceMemory writtenRows, DeviceMemory::zeroed(sizeof(int64_t), allocator));

  // A copy per launch rather than one kept beside the compiled code: the
  // bytes are few, and the code is shared by plans that differ in them.
  ARROW_ASSIGN_OR_RAISE(
      DeviceMemory literalBuffer,
      DeviceMemory::copyOf(literals.data(), static_cast<int64_t>(literals.size()), allocator));

  // Cleared, which is the launch having nothing to report.
  ARROW_ASSIGN_OR_RAISE(DeviceMemory status, DeviceMemory::zeroed(sizeof(MeldStatus), allocator));

  // The lanes work out their own rows from here, so what the kernel is
  // told is the whole range: start at nothing, step by one lane.
  int64_t start = 0;
  int64_t stride = 1;
  CUdeviceptr fragmentCountsPointer = inputs.fragmentCounts.address();
  CUdeviceptr literalPointer = literalBuffer.address();
  CUdeviceptr inputTablePointer = inputs.inputs.address();
  CUdeviceptr inputRowsPointer = inputs.inputRows.address();
  CUdeviceptr joinTablePointer = joins.any ? joins.pointers.address() : 0;
  CUdeviceptr outputTablePointer = outputTable.address();
  CUdeviceptr writtenRowsPointer = writtenRows.address();
  CUdeviceptr statusPointer = status.address();
  DeviceRunner::Argument arguments[] = {{&start, sizeof(start)},
                                        {&stride, sizeof(stride)},
                                        {&fragmentCountsPointer, sizeof(fragmentCountsPointer)},
                                        {&literalPointer, sizeof(literalPointer)},
                                        {&inputTablePointer, sizeof(inputTablePointer)},
                                        {&inputRowsPointer, sizeof(inputRowsPointer)},
                                        {&joinTablePointer, sizeof(joinTablePointer)},
                                        {&outputTablePointer, sizeof(outputTablePointer)},
                                        {&writtenRowsPointer, sizeof(writtenRowsPointer)},
                                        {&outputCapacity, sizeof(outputCapacity)},
                                        {&statusPointer, sizeof(statusPointer)}};
  ARROW_RETURN_NOT_OK(
      deviceRunner().runUnit(units, unit, shape.gridSize, shape.blockSize, arguments));

  KernelAnswer answer;
  MELD_CUDA_RETURN_NOT_OK(
      cuMemcpyDtoH(&answer.written, writtenRows.address(), sizeof(answer.written)),
      "read back how many rows were written");
  MELD_CUDA_RETURN_NOT_OK(cuMemcpyDtoH(&answer.status, status.address(), sizeof(answer.status)),
                          "read back what a launch reported");
  return answer;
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
      MELD_CUDA_RETURN_NOT_OK(cuMemcpyDtoH(values.mutable_data(),
                                           reinterpret_cast<CUdeviceptr>(device.values.data),
                                           valueBytes),
                              "read back a column");
    }
    if (!device.validity.present())
      continue;

    // The bits past the rows a unit reported are left as they arrived,
    // which is cleared, because the rows they belong to were never
    // claimed and so were never written.
    arrow::Buffer &validity = *data->buffers[0];
    int64_t validityBytes = effectivelyWrittenRows
                                ? arrow::bit_util::BytesForBits(*effectivelyWrittenRows)
                                : validity.size();
    if (validityBytes > 0) {
      MELD_CUDA_RETURN_NOT_OK(cuMemcpyDtoH(validity.mutable_data(),
                                           reinterpret_cast<CUdeviceptr>(device.validity.data),
                                           validityBytes),
                              "read back a column's validity");
    }
  }
  return arrow::Status::OK();
}

/// Reads back which slots the launch took and compacts over the copies of
/// its columns, a card being able to do neither.
arrow::Result<int64_t> DeviceGroupTable::compact() {
  std::vector<MeldSlotClaim> claims(slots_);
  MELD_CUDA_RETURN_NOT_OK(cuMemcpyDtoH(claims.data(), claims_.address(),
                                       static_cast<int64_t>(claims.size() * sizeof(MeldSlotClaim))),
                          "read back which slots hold a group");

  ARROW_ASSIGN_OR_RAISE(SmallVector<MeldColumn> columns, answerColumns(answer_));
  ARROW_ASSIGN_OR_RAISE(std::unique_ptr<HostGroupTable> host,
                        HostGroupTable::over(columns, groups_, slots_));

  // A slot a launch took says so in a word of its own, which is what it
  // takes to claim one with a single atomic. The table over the copies
  // shares nothing with anybody, so it says so the host's way instead:
  // one bit per slot.
  setGroupClaimsAfterLaunch(host->claims(), claims.data(), slots_);
  return host->compact();
}

/// Makes Arrow arrays of the first `rows` rows of what came back.
std::shared_ptr<arrow::RecordBatch> toRecordBatch(LaunchOutputs &outputs, int64_t rows,
                                                  const std::shared_ptr<arrow::Schema> &schema) {
  arrow::ArrayVector arrays;
  for (auto &data : outputs.host) {
    data->length = rows;
    data->null_count = arrow::kUnknownNullCount;
    arrays.push_back(arrow::MakeArray(data));
  }
  return arrow::RecordBatch::Make(schema, rows, std::move(arrays));
}

/// The most registers a lane of a plan's kernels may take, the runtime's
/// functions they call included. A kernel streams rows past a few loads and
/// atomics, and is bound by how many of those the card has in flight, which
/// is how many lanes it keeps resident: 64 lets a 256-lane block have four
/// of them to an SM where the 80 to 100 a unit takes unasked lets it have
/// two. The few registers it gives up spill to a cache that holds them.
constexpr unsigned maxRegistersPerLane = 64;

#if !MELD_ENABLE_NVJITLINK
/// The image of `modules`, linked by the driver for the card the current
/// context is on.
arrow::Result<std::string> linkWithDriver(ArrayRef<PtxModule> modules) {
  // Room for the driver to say why, which it will not otherwise: a link
  // that cannot resolve a call reports a plain error code and keeps the
  // name of the symbol to itself.
  std::string errors(4096, '\0');
  CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
                            CU_JIT_MAX_REGISTERS};
  void *values[] = {errors.data(), reinterpret_cast<void *>(errors.size()),
                    reinterpret_cast<void *>(static_cast<uintptr_t>(maxRegistersPerLane))};

  CUlinkState link = nullptr;
  MELD_CUDA_RETURN_NOT_OK(cuLinkCreate(std::size(options), options, values, &link),
                          "start linking a plan");
  auto closeLink = llvm::make_scope_exit([&] { cuLinkDestroy(link); });

  for (const PtxModule &module : modules) {
    // The driver reads the image but does not take it, and everything
    // handed over here outlives the link below.
    MELD_CUDA_RETURN_NOT_OK(cuLinkAddData(link, CU_JIT_INPUT_PTX, const_cast<char *>(module.ptx),
                                          std::strlen(module.ptx) + 1, module.name, 0, nullptr,
                                          nullptr),
                            module.name);
  }

  void *cubin = nullptr;
  size_t cubinBytes = 0;
  if (CUresult completed = cuLinkComplete(link, &cubin, &cubinBytes); completed != CUDA_SUCCESS)
    return arrow::Status::ExecutionError("could not link a plan for the GPU: ", errors.c_str());

  // The link owns what it answers with until it is destroyed, which is on
  // the way out of here, so the image is taken rather than pointed at.
  return std::string(static_cast<const char *>(cubin), cubinBytes);
}
#endif // !MELD_ENABLE_NVJITLINK

#if MELD_ENABLE_NVJITLINK
/// The image of `modules`, linked by nvJitLink for `architecture`.
arrow::Result<std::string> linkWithNvJitLink(ArrayRef<PtxModule> modules,
                                             const std::string &architecture) {
  std::string arch = "-arch=" + architecture;
  std::string registers = "-maxrregcount=" + std::to_string(maxRegistersPerLane);
  const char *options[] = {arch.c_str(), registers.c_str()};
  nvJitLinkHandle link = nullptr;
  if (nvJitLinkCreate(&link, std::size(options), options) != NVJITLINK_SUCCESS)
    return arrow::Status::ExecutionError("could not start linking a plan for ", architecture);
  auto closeLink = llvm::make_scope_exit([&] { nvJitLinkDestroy(&link); });

  // nvJitLink says why in a log of its own, which is read back on failure.
  auto failed = [&](const char *what) {
    std::string errors;
    if (size_t bytes = 0; nvJitLinkGetErrorLogSize(link, &bytes) == NVJITLINK_SUCCESS && bytes) {
      errors.resize(bytes);
      if (nvJitLinkGetErrorLog(link, errors.data()) != NVJITLINK_SUCCESS)
        errors.clear();
      while (!errors.empty() && (errors.back() == '\0' || errors.back() == '\n'))
        errors.pop_back();
    }
    return arrow::Status::ExecutionError("could not ", what, " for ", architecture,
                                         errors.empty() ? "" : ": ", errors);
  };

  for (const PtxModule &module : modules) {
    if (nvJitLinkAddData(link, NVJITLINK_INPUT_PTX, module.ptx, std::strlen(module.ptx) + 1,
                         module.name) != NVJITLINK_SUCCESS)
      return failed(module.name);
  }
  if (nvJitLinkComplete(link) != NVJITLINK_SUCCESS)
    return failed("link a plan");

  size_t cubinBytes = 0;
  if (nvJitLinkGetLinkedCubinSize(link, &cubinBytes) != NVJITLINK_SUCCESS)
    return failed("read back a linked plan");
  std::string cubin(cubinBytes, '\0');
  if (nvJitLinkGetLinkedCubin(link, cubin.data()) != NVJITLINK_SUCCESS)
    return failed("read back a linked plan");
  return cubin;
}
#endif // MELD_ENABLE_NVJITLINK

/// Assembles `ptx` for the card the current context is on and answers the
/// image made of it, which is what a module is loaded from.
arrow::Result<std::string> linkForDevice(const std::string &ptx) {
  // A plan does not arrive alone: what it calls rather than carries is
  // Meld's runtime, compiled for the device at build time and linked
  // against it here, so both sides stay PTX until the card they will run
  // on is known, which is now.
  SmallVector<PtxModule> modules = {{ptx.c_str(), "add the compiled plan"}};
  for (const char *module : deviceRuntimePtx())
    modules.push_back({module, "add Meld's runtime"});
  return assembleForCurrentCard(modules);
}

/// The plans loaded onto cards, keyed by the card itself (not the kind of
/// card) and the PTX. A module stays loaded for the life of the process;
/// it goes with the card's primary context.
struct ModuleCache {
  std::mutex mutex;
  llvm::StringMap<CUmodule> byPtx;
};

llvm::ManagedStatic<ModuleCache> loadedModules;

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

  /// The plan's compiled units, as the runner in use made them ready.
  std::shared_ptr<void> units;
  int major = 0;
  int minor = 0;

  /// Which card this is, as the driver names it: the UUID, which tells one
  /// card from another of the very same model and a MIG instance from the
  /// GPU it was carved out of. An ordinal would not: what device zero is
  /// depends on what the process was allowed to see.
  std::string uuid;

  /// The columns copied onto this card, which belong to the process and
  /// not to this device: see `DeviceFragmentCache`.
  CardResidency *columns = nullptr;

  /// Where every launch on this device takes its memory from.
  DeviceAllocator *allocator = nullptr;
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
  DeviceJoinTables joins;
  LaunchOutputs outputs;

  /// The table over the output buffers, when the unit groups.
  std::unique_ptr<GroupTableStorage> table;
};

//===----------------------------------------------------------------------===//
// DeviceFragmentCache
//===----------------------------------------------------------------------===//

void DeviceFragmentCache::setBudget(int64_t bytes) {
  std::lock_guard<std::mutex> held(residentColumns->mutex);
  // Remembered as well as applied, because a card Meld has not opened yet
  // is a card this was meant for too.
  residentColumns->budget = bytes;
  acrossCards([&](CardResidency &card) { card.columns.setBudget(bytes); });
}

CacheStatistics DeviceFragmentCache::statistics() {
  std::lock_guard<std::mutex> held(residentColumns->mutex);
  CacheStatistics total;
  for (auto &card : residentColumns->byCard) {
    CacheStatistics one = card.second->columns.statistics();
    total.hits += one.hits;
    total.misses += one.misses;
    total.evictions += one.evictions;
    total.bytes += one.bytes;
    total.budget += one.budget;
  }
  return total;
}

void DeviceFragmentCache::clear() {
  std::lock_guard<std::mutex> held(residentColumns->mutex);
  acrossCards([](CardResidency &card) { card.columns.clear(); });
}

//===----------------------------------------------------------------------===//
// CudaDevice
//===----------------------------------------------------------------------===//

CudaDevice::CudaDevice(std::unique_ptr<State> state) : state(std::move(state)) {}

CudaDevice::~CudaDevice() {
  state->units.reset();
  if (state->context)
    cuDevicePrimaryCtxRelease(state->device);
}

arrow::Result<std::unique_ptr<CudaDevice>> CudaDevice::open(int ordinal,
                                                            DeviceAllocator *allocator) {
  MELD_CUDA_RETURN_NOT_OK(cuInit(0), "reach the driver");

  // Where this target puts a group table, said once the target is known
  // to be reachable at all.
  static const DeviceHashTable hash;
  registerGroupTableAllocator(Target::Gpu, &hash);

  int count = 0;
  MELD_CUDA_RETURN_NOT_OK(cuDeviceGetCount(&count), "count the GPUs");
  if (count == 0)
    return arrow::Status::ExecutionError("this machine has no GPU");
  if (count == 1 && ordinal != 0)
    return arrow::Status::ExecutionError("there is no GPU ", ordinal,
                                         "; this machine has one, GPU 0");
  if (ordinal < 0 || ordinal >= count)
    return arrow::Status::ExecutionError("there is no GPU ", ordinal, "; this machine has ", count,
                                         ", numbered 0 to ", count - 1);

  auto state = std::make_unique<State>();
  state->allocator = allocator ? allocator : &defaultDeviceAllocator();
  MELD_CUDA_RETURN_NOT_OK(cuDeviceGet(&state->device, ordinal), "open a GPU");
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

  // By UUID, so that what this card holds is found again whichever
  // `CudaDevice` is the one asking.
  ARROW_ASSIGN_OR_RAISE(state->columns, residencyOf(state->uuid, state->device));

  return std::unique_ptr<CudaDevice>(new CudaDevice(std::move(state)));
}

std::string CudaDevice::architecture() const {
  return "sm_" + std::to_string(state->major) + std::to_string(state->minor);
}

arrow::Result<std::string> mlir::meld::assembleForCurrentCard(ArrayRef<PtxModule> modules) {
#if MELD_ENABLE_NVJITLINK
  CUdevice device = 0;
  int major = 0;
  int minor = 0;
  MELD_CUDA_RETURN_NOT_OK(cuCtxGetDevice(&device), "find the current context's GPU");
  MELD_CUDA_RETURN_NOT_OK(
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
      "ask a GPU what it is");
  MELD_CUDA_RETURN_NOT_OK(
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
      "ask a GPU what it is");
  return linkWithNvJitLink(modules, "sm_" + std::to_string(major) + std::to_string(minor));
#else
  return linkWithDriver(modules);
#endif
}

arrow::Result<std::shared_ptr<void>> mlir::meld::loadUnitsAsModule(const std::string &ptx,
                                                                   StringRef card) {
  // Assembling PTX for a card and loading the image both take milliseconds,
  // which a plan run once per batch would pay every batch.
  std::string key = card.str() + "\n" + ptx;
  // The cache holds the module, so what a run is handed does not unload it.
  auto lent = [](CUmodule module) { return std::shared_ptr<void>(module, [](void *) {}); };
  {
    std::lock_guard<std::mutex> held(loadedModules->mutex);
    auto cached = loadedModules->byPtx.find(key);
    if (cached != loadedModules->byPtx.end())
      return lent(cached->second);
  }

  ARROW_ASSIGN_OR_RAISE(std::string cubin, linkForDevice(ptx));
  CUmodule module = nullptr;
  MELD_CUDA_RETURN_NOT_OK(cuModuleLoadData(&module, cubin.data()), "load the compiled plan");

  std::lock_guard<std::mutex> held(loadedModules->mutex);
  auto [entry, inserted] = loadedModules->byPtx.try_emplace(key, module);
  // Another run loaded the same plan meanwhile; theirs is the one kept.
  if (!inserted)
    MELD_CUDA_RETURN_NOT_OK(cuModuleUnload(module), "unload a plan loaded twice");
  return lent(entry->second);
}

arrow::Status mlir::meld::launchUnit(void *module, StringRef unit, unsigned gridSize,
                                     unsigned blockSize,
                                     ArrayRef<DeviceRunner::Argument> arguments) {
  CUfunction function = nullptr;
  MELD_CUDA_RETURN_NOT_OK(
      cuModuleGetFunction(&function, static_cast<CUmodule>(module), unit.str().c_str()),
      "find a compiled unit");
  SmallVector<void *, 12> pointers;
  for (const DeviceRunner::Argument &argument : arguments)
    pointers.push_back(const_cast<void *>(argument.bytes));
  MELD_CUDA_RETURN_NOT_OK(cuLaunchKernel(function, gridSize, 1, 1, blockSize, 1, 1,
                                         /*sharedMemBytes=*/0, /*stream=*/nullptr, pointers.data(),
                                         nullptr),
                          "launch a compiled unit");
  MELD_CUDA_RETURN_NOT_OK(cuCtxSynchronize(), "finish a launch");
  return arrow::Status::OK();
}

arrow::Status CudaDevice::load(const std::string &ptx) {
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(state->context), "use a context");
  ARROW_ASSIGN_OR_RAISE(state->units, deviceRunner().loadUnits(ptx, state->uuid));
  return arrow::Status::OK();
}

arrow::Result<BoundTable> CudaDevice::tableOnCard(const arrow::Table &table) {
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(state->context), "use a context");
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::RecordBatch> rows, table.CombineChunksToBatch());
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> whole,
                        arrow::Table::FromRecordBatches({rows}));
  ARROW_ASSIGN_OR_RAISE(BoundTable onCard, BoundTable::fromArrow(*whole));

  DeviceWork work{state->allocator, /*stream=*/nullptr};
  for (BoundColumn &column : onCard.columns) {
    for (ColumnChunk &chunk : column.chunks) {
      // Counted while the bitmap is still here to count.
      if (chunk.validity.present() && chunk.nullCount < 0) {
        BoundColumn one{column.field, std::nullopt, {chunk}};
        ARROW_ASSIGN_OR_RAISE(chunk.nullCount, one.nullCount());
      }
      if (chunk.values.present()) {
        ARROW_ASSIGN_OR_RAISE(chunk.values, copyToDeviceMemory(chunk.values, work));
      }
      if (chunk.validity.present()) {
        ARROW_ASSIGN_OR_RAISE(chunk.validity, copyToDeviceMemory(chunk.validity, work));
      }
    }
  }
  return onCard;
}

arrow::Result<BuildSideTable> CudaDevice::buildJoinTable(ArrayRef<const Fragment *> fragments,
                                                         const arrow::Schema &schema,
                                                         ArrayRef<unsigned> keyColumns,
                                                         uint64_t nullSafeKeys) {
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(state->context), "use a context");
  return BuildSideTable::buildOver(fragments, schema, keyColumns, nullSafeKeys, state->allocator);
}

arrow::Result<CudaLaunchExecutor> CudaDevice::prepareInputAndOutput(
    ArrayRef<const Fragment *> fragments, ArrayRef<int64_t> fragmentCounts,
    const std::shared_ptr<arrow::Schema> &outputSchema, int64_t outputCapacity, GroupShape groups,
    GroupKeyFields keyFields, ArrayRef<const BuildSideTable *> joins) {
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(state->context), "use a context");

  auto prepared = std::make_unique<CudaLaunchExecutor::State>();
  prepared->device = this;
  prepared->outputSchema = outputSchema;
  prepared->capacity = outputCapacity;
  prepared->groups = groups;

  // The launch holds both sides of the copy until its answer has been read
  // back, which is what keeps the device memory it works over. The columns
  // it reads it holds alongside the card's cache, so this is a copy only
  // of what the card has not got.
  DeviceAllocator &allocator = *state->allocator;
  ARROW_ASSIGN_OR_RAISE(prepared->inputs,
                        inputsToDevice(fragments, fragmentCounts, *state->columns, allocator));
  ARROW_ASSIGN_OR_RAISE(prepared->joins, joinTablesToDevice(joins, allocator));
  ARROW_ASSIGN_OR_RAISE(prepared->outputs,
                        allocateOutputs(*outputSchema, outputCapacity, allocator));
  if (groups.groups()) {
    const GroupTableAllocator *tables = groupTableAllocatorFor(Target::Gpu, groups.tableKind);
    if (!tables)
      return arrow::Status::NotImplemented("a GPU puts no group table of kind '",
                                           groups.tableKind.str(), "'");

    // The widths and the validity each column admits are the answer's;
    // where the launch writes them is the card's.
    ARROW_ASSIGN_OR_RAISE(SmallVector<MeldColumn> columns, answerColumns(prepared->outputs.host));
    for (auto [column, device] : llvm::zip_equal(columns, prepared->outputs.device.columns)) {
      column.values = const_cast<void *>(device.values.data);
      column.validity = static_cast<uint8_t *>(const_cast<void *>(device.validity.data));
    }

    ARROW_ASSIGN_OR_RAISE(prepared->table, tables->allocate(columns, prepared->outputs.host, groups,
                                                            keyFields, outputCapacity, &allocator));

    // What the columns cannot say about the table follows them, exactly
    // as on the CPU: the table's own pointers after the last column's
    // pair.
    for (void *pointer : prepared->table->unitPointers())
      prepared->outputs.device.pointers.push_back(reinterpret_cast<CUdeviceptr>(pointer));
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

arrow::Result<std::variant<int64_t, LaunchIncomplete>>
CudaLaunchExecutor::runKernel(StringRef kernel, GpuLaunchShape shape, ArrayRef<uint8_t> literals) {
  const CudaDevice::State &card = *state->device->state;
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(card.context), "use a context");

  ARROW_ASSIGN_OR_RAISE(KernelAnswer answer,
                        launch(card.units.get(), kernel, state->inputs, state->joins,
                               state->outputs.device, state->capacity, shape, literals,
                               *card.allocator));
  if (answer.status != meldStatusOk)
    return LaunchIncomplete{answer.status};

  // The lanes went on claiming rows they had nowhere to put, so what they
  // claimed is the room to run the launch over instead of this.
  if (!state->groups.groups() && answer.written > state->capacity)
    return LaunchIncomplete{meldStatusOutputFull, answer.written};
  return answer.written;
}

arrow::Result<DeviceLaunchAnswer>
CudaLaunchExecutor::runForDeviceResult(StringRef kernel, GpuLaunchShape shape,
                                       ArrayRef<uint8_t> literals) {
  ARROW_ASSIGN_OR_RAISE(auto rowsWritten, runKernel(kernel, shape, literals));
  if (auto *stopped = std::get_if<LaunchIncomplete>(&rowsWritten))
    return DeviceLaunchAnswer{*stopped};
  int64_t rows = std::get<int64_t>(rowsWritten);

  const arrow::Schema &schema = *state->outputSchema;
  DeviceWork work{state->device->state->allocator, /*stream=*/nullptr};
  std::vector<SlotColumn> columns;
  for (auto [data, column] : llvm::zip_equal(state->outputs.host, state->outputs.device.columns)) {
    int32_t bytes = data->type->id() == arrow::Type::BOOL
                        ? 0
                        : static_cast<const arrow::FixedWidthType &>(*data->type).bit_width() / 8;
    columns.push_back({column.values, column.validity, bytes});
  }

  if (state->table) {
    auto claims = state->table->claimsOnCard();
    if (!claims)
      return arrow::Status::NotImplemented("a group table of kind '", state->groups.tableKind.str(),
                                           "' is not packed on the card");
    ARROW_ASSIGN_OR_RAISE(CompactedSlots compacted,
                          compactSlotsOnDevice(claims->claims, claims->slots, columns, work));
    rows = compacted.rows;
    columns = std::move(compacted.columns);
  }

  BoundTable answer;
  answer.rows = rows;
  for (auto [field, column] : llvm::zip_equal(schema.fields(), columns)) {
    ColumnChunk chunk;
    chunk.rows = rows;
    if (field->type()->id() == arrow::Type::STRING) {
      ARROW_ASSIGN_OR_RAISE(StringsOnDevice strings, gatherStringKeysOnDevice(column, rows, work));
      chunk.values = std::move(strings.offsets);
      chunk.channels.push_back(EncodedChannel{std::move(strings.chars)});
    } else {
      chunk.values = column.values;
      chunk.values.bytes = valuesBytesFor(*field->type(), rows);
    }
    chunk.nullCount = 0;
    if (column.validity.present()) {
      chunk.validity = column.validity;
      chunk.validity.bytes = arrow::bit_util::BytesForBits(rows);
      chunk.nullCount = -1;
    }
    BoundColumn bound;
    bound.field = field;
    bound.chunks.push_back(std::move(chunk));
    answer.columns.push_back(std::move(bound));
  }
  return DeviceLaunchAnswer{std::move(answer)};
}

arrow::Result<LaunchAnswer> CudaLaunchExecutor::runForHostResult(StringRef kernel,
                                                                 GpuLaunchShape shape,
                                                                 ArrayRef<uint8_t> literals) {
  // String keys point at bytes on the card, so they are gathered there.
  if (llvm::any_of(state->outputs.host,
                   [](const auto &data) { return holdsStringKeys(*data->type); })) {
    ARROW_ASSIGN_OR_RAISE(DeviceLaunchAnswer onCard, runForDeviceResult(kernel, shape, literals));
    if (auto *stopped = std::get_if<LaunchIncomplete>(&onCard))
      return LaunchAnswer{*stopped};
    ARROW_ASSIGN_OR_RAISE(BoundTable onHost, tableToHost(std::get<BoundTable>(onCard)));
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> table, onHost.toArrow());
    ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::RecordBatch> batch, table->CombineChunksToBatch());
    return LaunchAnswer{std::move(batch)};
  }

  ARROW_ASSIGN_OR_RAISE(auto rowsWritten, runKernel(kernel, shape, literals));
  if (auto *stopped = std::get_if<LaunchIncomplete>(&rowsWritten))
    return LaunchAnswer{*stopped};
  int64_t written = std::get<int64_t>(rowsWritten);

  // A unit that groups says nothing about how many rows it wrote, and
  // where they are is what the claims answer once they are back here, so
  // there is no prefix to copy and all of its buffers come over. The
  // check above is what makes the prefix fit for every other unit.
  std::optional<int64_t> effectivelyWrittenRows;
  if (!state->groups.groups())
    effectivelyWrittenRows = written;
  ARROW_RETURN_NOT_OK(outputsToHost(state->outputs, effectivelyWrittenRows));

  // A unit that groups leaves each group where its keys sent it and says
  // nothing about how many it met: the table is what answers that, and
  // only once it is back here.
  if (state->table) {
    ARROW_ASSIGN_OR_RAISE(written, state->table->compact());
  }

  return LaunchAnswer{toRecordBatch(state->outputs, written, state->outputSchema)};
}

//===----------------------------------------------------------------------===//
// Tables on the card
//===----------------------------------------------------------------------===//

namespace {

/// Meld's own reservations, which take room from the fragment caches.
class ReservingAllocator : public DeviceAllocator {
public:
  arrow::Result<void *> allocate(int64_t bytes, void *) override {
    ARROW_ASSIGN_OR_RAISE(CUdeviceptr pointer, reserveOnDevice(bytes));
    return reinterpret_cast<void *>(pointer);
  }

  void deallocate(void *pointer, int64_t, void *) override {
    cuMemFree(reinterpret_cast<CUdeviceptr>(pointer));
  }
};

/// Makes the primary context of the first GPU this thread's.
arrow::Status useFirstCard() {
  MELD_CUDA_RETURN_NOT_OK(cuInit(0), "reach the driver");
  CUdevice device = 0;
  MELD_CUDA_RETURN_NOT_OK(cuDeviceGet(&device, 0), "open a GPU");
  CUcontext context = nullptr;
  // Retained for good: what is copied there outlives this call.
  MELD_CUDA_RETURN_NOT_OK(cuDevicePrimaryCtxRetain(&context, device), "make a context");
  MELD_CUDA_RETURN_NOT_OK(cuCtxSetCurrent(context), "use a context");
  return arrow::Status::OK();
}

} // namespace

DeviceAllocator &mlir::meld::defaultDeviceAllocator() {
  static ReservingAllocator allocator;
  return allocator;
}

arrow::Result<DataBuffer> mlir::meld::allocateOnDevice(DeviceAllocator &allocator, int64_t bytes,
                                                       void *stream) {
  int64_t reserved = reservedFor(bytes);
  ARROW_ASSIGN_OR_RAISE(void *pointer, allocator.allocate(reserved, stream));
  std::shared_ptr<void> owner(pointer, [&allocator, reserved, stream](void *allocated) {
    allocator.deallocate(allocated, reserved, stream);
  });
  return DataBuffer::device(pointer, bytes, std::move(owner));
}

arrow::Result<BoundTable> mlir::meld::tableToDevice(const BoundTable &table,
                                                    DeviceAllocator &allocator) {
  ARROW_RETURN_NOT_OK(useFirstCard());
  auto toCard = [&](const DataBuffer &buffer) -> arrow::Result<DataBuffer> {
    if (!buffer.present() || buffer.onDevice())
      return buffer;
    ARROW_ASSIGN_OR_RAISE(DataBuffer copied, allocateOnDevice(allocator, buffer.bytes, nullptr));
    if (buffer.bytes > 0)
      MELD_CUDA_RETURN_NOT_OK(
          cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(copied.data), buffer.data, buffer.bytes),
          "copy a column to");
    return copied;
  };

  BoundTable onCard = table;
  for (BoundColumn &column : onCard.columns) {
    for (ColumnChunk &chunk : column.chunks) {
      // Counted while the bitmap is still here to count.
      if (chunk.validity.present() && chunk.nullCount < 0 && !chunk.validity.onDevice()) {
        BoundColumn one{column.field, column.encoding, {chunk}};
        ARROW_ASSIGN_OR_RAISE(chunk.nullCount, one.nullCount());
      }
      ARROW_ASSIGN_OR_RAISE(chunk.values, toCard(chunk.values));
      ARROW_ASSIGN_OR_RAISE(chunk.validity, toCard(chunk.validity));
      for (EncodedChannel &channel : chunk.channels) {
        ARROW_ASSIGN_OR_RAISE(channel.buffer, toCard(channel.buffer));
      }
    }
  }
  return onCard;
}

arrow::Result<BoundTable> mlir::meld::tableToHost(const BoundTable &table) {
  ARROW_RETURN_NOT_OK(useFirstCard());
  auto toHost = [](const DataBuffer &buffer) -> arrow::Result<DataBuffer> {
    if (!buffer.present() || !buffer.onDevice())
      return buffer;
    return copyToHostMemory(buffer);
  };

  BoundTable onHost = table;
  for (BoundColumn &column : onHost.columns) {
    for (ColumnChunk &chunk : column.chunks) {
      ARROW_ASSIGN_OR_RAISE(chunk.values, toHost(chunk.values));
      ARROW_ASSIGN_OR_RAISE(chunk.validity, toHost(chunk.validity));
      for (EncodedChannel &channel : chunk.channels) {
        ARROW_ASSIGN_OR_RAISE(channel.buffer, toHost(channel.buffer));
      }
    }
  }
  return onHost;
}

#endif // MELD_ENABLE_CUDA
