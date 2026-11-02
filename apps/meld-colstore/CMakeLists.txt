# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# meld-colstore: tables kept on disk as Meld binds them, encoded columns
# and all. See README.md.
#
# This is an application and not part of Meld. It links Meld's public
# libraries and includes its public headers; it reaches into neither.

add_library(MeldColstore STATIC lib/ColumnStore.cpp)

# Meld is built with LLVM's flags, and a library linked into the same binary
# has to agree with it about RTTI and exceptions.
llvm_update_compile_flags(MeldColstore)

target_include_directories(MeldColstore
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# The headers and not the libraries, which the executable links: a static
# library in front of LLVM changes the order the linker reaches its
# archives in.
target_include_directories(MeldColstore SYSTEM PUBLIC
  $<TARGET_PROPERTY:MLIRMeldExecution,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(MeldColstore
  PUBLIC ${MELD_ARROW})

add_llvm_executable(meld-colstore tools/meld-colstore.cpp)

llvm_update_compile_flags(meld-colstore)

target_link_libraries(meld-colstore
  PRIVATE
  MeldColstore
  MLIRCodecDialect
  MLIRMeldDialect
  MLIRMeldExecution
  MLIRIR
  MLIRParser
  MLIRSupport)

# After them, not among them, as meld-run links them.
target_link_libraries(meld-colstore
  PRIVATE
  MeldBuiltinLowering
  MeldBuiltinExecution
  )

# The JIT resolves the runtime symbols the generated code calls out of this
# process, as it does in meld-run.
export_executable_symbols(meld-colstore)

add_subdirectory(test)
