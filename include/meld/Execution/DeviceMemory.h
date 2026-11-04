//===- DeviceMemory.h - A reservation on the card ---------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Memory on the device this process is using, for the things a launch is
// handed beyond its columns. Public so that a group table written outside
// Meld has a device half at all: the table is memory, and the memory is
// here.
//
// It says nothing about CUDA. What a caller does with one of these is put
// bytes in it and tell a unit where they are, and an address is a number.
// Where the memory comes from is the allocator's to say, which is how a
// system Meld runs inside gives it memory of its own.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_EXECUTION_DEVICEMEMORY_H
#define MELD_EXECUTION_DEVICEMEMORY_H

#include <arrow/result.h>
#include <arrow/status.h>

#include <cstdint>

namespace mlir::meld {

/// Where device memory comes from. Memory is asked for on the card whose
/// context is current, ordered on `stream` (a `CUstream`, null for the
/// default one), and given back once nothing Meld handed out holds it any
/// longer. The allocator has to outlive what it allocated.
///
/// A system Meld runs inside hands its own, so that what Meld takes is
/// counted and pooled with the rest of what that system takes.
class DeviceAllocator {
public:
  virtual ~DeviceAllocator() = default;
  virtual arrow::Result<void *> allocate(int64_t bytes, void *stream) = 0;
  virtual void deallocate(void *pointer, int64_t bytes, void *stream) = 0;
};

/// Meld's own: reservations that take room from the cards' fragment caches
/// when there is none, and are freed when let go of.
DeviceAllocator &defaultDeviceAllocator();

/// A reservation on the device, given back to its allocator with the
/// object.
///
/// There has to be a device to reserve on, which there is while a plan is
/// being run on one and is not otherwise: these are made while a launch is
/// being prepared, from the run's allocator, and nowhere else.
class DeviceMemory {
public:
  DeviceMemory() = default;
  ~DeviceMemory();

  DeviceMemory(DeviceMemory &&other) noexcept;
  DeviceMemory &operator=(DeviceMemory &&other) noexcept;

  DeviceMemory(const DeviceMemory &) = delete;
  DeviceMemory &operator=(const DeviceMemory &) = delete;

  /// Room for `bytes` from `allocator`, with nothing in it.
  ///
  /// A full card is not a card with nothing to spare: most of what fills
  /// one is columns Meld's cache is keeping against a query that may never
  /// come. Meld's own allocator takes room from there when it finds none,
  /// a column at a time, and fails only once the card holds nothing it
  /// could give back.
  static arrow::Result<DeviceMemory> zeroed(int64_t bytes,
                                            DeviceAllocator &allocator = defaultDeviceAllocator());

  /// Room for `bytes` from `allocator`, holding a copy of what is at
  /// `host`.
  static arrow::Result<DeviceMemory> copyOf(const void *host, int64_t bytes,
                                            DeviceAllocator &allocator = defaultDeviceAllocator());

  /// Reads the first `bytes` of it back into `host`.
  arrow::Status readInto(void *host, int64_t bytes) const;

  /// Where it is, as the card addresses it, which is the number a unit is
  /// handed. Zero where nothing is reserved.
  uint64_t address() const { return address_; }

private:
  static arrow::Result<DeviceMemory> reserve(int64_t bytes, DeviceAllocator &allocator);

  uint64_t address_ = 0;
  int64_t reserved_ = 0;
  DeviceAllocator *allocator_ = nullptr;
};

} // namespace mlir::meld

#endif // MELD_EXECUTION_DEVICEMEMORY_H
