# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# A suite of its own, with a target of its own: `check-meld` is Meld's, and
# stays passing whether or not this application is built.

set(MELD_SERVER_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(MELD_SERVER_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/..)
set(MELD_SERVER_TOOLS_DIR ${CMAKE_BINARY_DIR}/bin)

# A query is only served if something asks for it, and Flight SQL ships no
# command line client here, so the thing that asks is built here and is no
# part of the application.
add_llvm_executable(meld-flight-roundtrip tools/meld-flight-roundtrip.cpp)
llvm_update_compile_flags(meld-flight-roundtrip)
target_link_libraries(meld-flight-roundtrip
  PRIVATE
  MeldServerService
  MLIRMeldDialect
  MLIRMeldExecution
  MLIRIR
  MLIRSupport)
export_executable_symbols(meld-flight-roundtrip)

get_property(MELD_SQL_DUCKDB_RPATH GLOBAL PROPERTY MELD_SQL_DUCKDB_RPATH)
if(MELD_SQL_DUCKDB_RPATH)
  set_property(TARGET meld-flight-roundtrip APPEND PROPERTY
    BUILD_RPATH "${MELD_SQL_DUCKDB_RPATH}")
endif()

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

# After them, not among them: these archives call into the libraries above
# and nothing calls into them, so they go last and leave LLVM's own order
# alone.
target_link_libraries(meld-flight-roundtrip
  PRIVATE
  MeldBuiltinLowering
  MeldBuiltinExecution
  )

add_lit_testsuite(check-meld-server "Running the meld-server tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS meld-server meld-flight-roundtrip
  )
set_target_properties(check-meld-server PROPERTIES FOLDER "Tests")
