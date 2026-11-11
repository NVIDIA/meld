//===- DeviceRuntime.cpp - Meld's runtime, as a GPU can load it -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Where the runtime's device half ends up. It is the same source as the
// host half, compiled a second time by nvcc into relocatable PTX and
// carried here as a string, because a plan is loaded on a machine that is
// promised nothing but a driver and cannot be sent off to compile one.
//
//===----------------------------------------------------------------------===//

#include "meld/Runtime/DeviceRuntime.h"

#include "meld/Config.h"

#if MELD_ENABLE_DEVICE_RUNTIME
namespace {

const char datesPtx[] =
#include "meld/Runtime/DatesPtx.inc"
    ;

const char decimalsPtx[] =
#include "meld/Runtime/DecimalsPtx.inc"
    ;

const char groupTablePtx[] =
#include "meld/Runtime/GroupTablePtx.inc"
    ;

const char joinTablePtx[] =
#include "meld/Runtime/JoinTablePtx.inc"
    ;

const char stringsPtx[] =
#include "meld/Runtime/StringsPtx.inc"
    ;

const char *const modules[] = {datesPtx, decimalsPtx, groupTablePtx, joinTablePtx, stringsPtx};

} // namespace
#endif

std::span<const char *const> mlir::meld::deviceRuntimePtx() {
#if MELD_ENABLE_DEVICE_RUNTIME
  return modules;
#else
  // This build had no nvcc to compile the runtime with, so a plan that
  // would call it cannot be run on a GPU. The lowering says so rather
  // than leaving it to be found out at load time.
  return {};
#endif
}
