# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The implementations Meld ships with, which the libraries above neither
# link nor name; see README.md.
#
# Two libraries because the two faces link against different things, and a
# program that only lowers a plan should not be made to find Arrow. Plain
# libraries rather than MLIR ones: these export nothing and register no
# dialect, and naming them as MLIR libraries puts them among the ones an
# executable's LLVM components are worked out from, which reorders the
# archives it links.

add_library(MeldBuiltinLowering STATIC
  AggregateFolds.cpp
  HashGroupTableKind.cpp
  Lowering.cpp
  MeasureLayouts.cpp)

add_library(MeldBuiltinExecution STATIC
  AggregateCombines.cpp)

foreach(library MeldBuiltinLowering MeldBuiltinExecution)
  # Meld is built with LLVM's flags, and a library linked into the same
  # binary has to agree with it about RTTI and exceptions.
  llvm_update_compile_flags(${library})
  target_include_directories(${library}
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
endforeach()

# The headers only, and not the libraries: a static library in front of
# LLVM changes the order the linker reaches its archives in, and objects
# that nothing has yet asked for — the passes that register themselves with
# LLVM's codegen among them — are then left out. What these call is in the
# executable already, which is the only thing that links them.
target_include_directories(MeldBuiltinLowering SYSTEM PRIVATE
  $<TARGET_PROPERTY:MLIRMeldConversion,INTERFACE_INCLUDE_DIRECTORIES>)
target_include_directories(MeldBuiltinExecution SYSTEM PRIVATE
  $<TARGET_PROPERTY:MLIRMeldExecution,INTERFACE_INCLUDE_DIRECTORIES>)
