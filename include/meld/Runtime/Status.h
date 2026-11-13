//===- Status.h - What a unit says went wrong -------------------*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// A unit cannot stop and it cannot throw, thus it returns an error code to
// the host.
//
//===----------------------------------------------------------------------===//

#ifndef MELD_RUNTIME_STATUS_H
#define MELD_RUNTIME_STATUS_H

#include <cstdint>

/// There is one per call, so the width is simply what `atomicCAS` takes.
using MeldStatus = int32_t;

enum : MeldStatus {
  /// NB: Has to be zero, the word is handed to a launch cleared.
  meldStatusOk = 0,
  meldStatusGroupTableFull = 1,
  meldStatusOutputFull = 2,
  /// An arithmetic came to more digits than its result holds.
  meldStatusOverflow = 3,
};

#endif // MELD_RUNTIME_STATUS_H
