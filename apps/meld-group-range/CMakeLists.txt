# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# meld-group-range: a group table Meld does not have, written outside it.
# See README.md.
#
# This is an application and not part of Meld. It links Meld's public
# libraries and includes its public headers; it reaches into neither.

set(MELD_GROUP_RANGE_SOURCES
  lib/RangeGroupTableKind.cpp
  lib/RangeGroupTableStorage.cpp
  lib/RangeMetadata.cpp)

# A table on a card needs a build that can reach one. The emitted half is
# the same code either way, so this is the whole of the difference.
if(MELD_ENABLE_CUDA)
  list(APPEND MELD_GROUP_RANGE_SOURCES lib/RangeGroupTableDevice.cpp)
endif()

add_library(MeldGroupRange STATIC ${MELD_GROUP_RANGE_SOURCES})

# Meld is built with LLVM's flags, and a library linked into the same binary
# has to agree with it about RTTI and exceptions.
llvm_update_compile_flags(MeldGroupRange)

target_include_directories(MeldGroupRange
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/lib)

# The headers of the two faces, and neither library: a static library in
# front of LLVM changes the order the linker reaches its archives in, and
# what this calls is in the executable already. The same reason the
# built-in implementations under `plugins` are linked the way they are.
target_include_directories(MeldGroupRange SYSTEM PRIVATE
  $<TARGET_PROPERTY:MLIRMeldExecution,INTERFACE_INCLUDE_DIRECTORIES>)

add_subdirectory(test)
