# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# meld-velox: Meld under Velox, and so under Presto. See README.md.
#
# This is an application and not part of Meld. It links Meld's public
# libraries and includes its public headers; it reaches into neither.
#
# What is built here is the half that is Meld's: a shared library with a C
# interface, which Velox loads rather than links. The half that is Velox's
# is under `velox/` and is built by Presto, against Velox's headers; nothing
# here compiles it.

add_library(MeldVelox SHARED lib/MeldVelox.cpp)
set_target_properties(MeldVelox PROPERTIES OUTPUT_NAME meld-velox)

llvm_update_compile_flags(MeldVelox)

target_include_directories(MeldVelox
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_link_libraries(MeldVelox
  PRIVATE
  MLIRMeldDialect
  MLIRMeldExecution
  MLIRIR
  MLIRParser
  MLIRSupport)

# After them, not among them, as for meld-run.
target_link_libraries(MeldVelox
  PRIVATE
  MeldBuiltinLowering
  MeldBuiltinExecution)

# MLIR is in here twice over: the archives Meld names, and libMLIR.so,
# which is cut from the same sources. There has to be one copy of what the
# two share in the process, and it is the archives', which is the reason a
# Meld executable exports its symbols. This library exports them for the
# same reason, so that libMLIR.so binds to them rather than to its own, and
# neither hides them nor binds them to itself.
#
# What keeps them from the host is that the host loads this library with
# RTLD_LOCAL, which leaves everything it defines out of the scope the
# host's own symbols are looked up in.
target_link_options(MeldVelox PRIVATE "LINKER:--no-undefined")

add_subdirectory(test)
