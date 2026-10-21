# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# A suite of its own, with a target of its own: `check-meld` is Meld's, and
# stays passing whether or not this application is built.

set(MELD_GROUP_RANGE_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(MELD_GROUP_RANGE_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/..)

# An application's binary goes beside the ones it is built next to.
set(MELD_GROUP_RANGE_TOOLS_DIR ${CMAKE_BINARY_DIR}/bin)

# Nothing in Meld can run a plan through a table Meld does not have, so the
# thing that asks is built here and is no part of the application.
add_llvm_executable(meld-group-range-run tools/meld-group-range-run.cpp)
llvm_update_compile_flags(meld-group-range-run)

target_link_libraries(meld-group-range-run
  PRIVATE
  MLIRMeldDialect
  MLIRMeldExecution
  MLIRIR
  MLIRParser
  MLIRSupport)

# After them, for the reason `plugins` is: a static library in front of LLVM
# reorders the archives behind it.
target_link_libraries(meld-group-range-run
  PRIVATE
  MeldBuiltinLowering
  MeldBuiltinExecution
  MeldGroupRange)

# ON and OFF are not words Python knows.
llvm_canonicalize_cmake_booleans(MELD_ENABLE_CUDA)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

add_lit_testsuite(check-meld-group-range "Running the meld-group-range tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS meld-group-range-run
  )
set_target_properties(check-meld-group-range PROPERTIES FOLDER "Tests")
