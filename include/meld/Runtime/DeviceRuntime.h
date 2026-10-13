//===- DeviceRuntime.h - Meld's runtime, as a GPU can load it ---*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_DEVICERUNTIME_H
#define MELD_RUNTIME_DEVICERUNTIME_H

#include <span>

namespace mlir::meld {

/// Meld's runtime compiled for the device, as relocatable PTX, or nothing
/// when this build has none. A unit compiled for a GPU calls into it, so
/// the two are linked together before the plan is loaded.
///
/// It is PTX rather than machine code because which card it will run on is
/// not known until then, and it is relocatable because the call it answers
/// comes from a module compiled separately.
std::span<const char *const> deviceRuntimePtx();

} // namespace mlir::meld

#endif // MELD_RUNTIME_DEVICERUNTIME_H
