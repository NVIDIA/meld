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
# does not hide them.
#
# What keeps them from the host is that the host loads this library with
# RTLD_LOCAL, which leaves everything it defines out of the scope the
# host's own symbols are looked up in. That is one direction only: the
# library's own references are looked up in the host's scope first, and a
# host that exports what the library also defines would win. Arrow's
# inline functions and templates, compiled into Meld's objects, are what
# presto_server exports from an Arrow of another version. -Bsymbolic binds
# every reference to what the library defines to the library's definition
# here, and libMLIR.so, which binds to the library's MLIR, agrees with it.
target_link_options(MeldVelox PRIVATE
  "LINKER:-Bsymbolic"
  "LINKER:--no-undefined")

# What the library does not define is looked up when it is loaded, and the
# host's Arrow is found first. Linked from its archives, Arrow is defined
# here, and hidden, so that nothing is left to look up. Linked shared, it
# cannot be, and the host refuses to load the library beside an Arrow it
# exports.
if(MELD_ARROW_STATIC)
  target_link_options(MeldVelox PRIVATE
    "LINKER:--exclude-libs,libarrow.a:libarrow_compute.a")
endif()

add_subdirectory(test)
