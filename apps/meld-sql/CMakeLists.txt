# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# meld-sql: SQL on Meld. DuckDB plans the query, the plan comes back as
# Substrait, and the importer turns that into the meld dialect, which Meld
# compiles and runs.
#
# This is an application and not part of Meld. It links Meld's public
# libraries and includes its public headers; it reaches into neither.

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(DuckDB)

add_library(MeldSqlFrontend STATIC
  lib/Catalog.cpp
  lib/SqlPlanner.cpp
  lib/SubstraitImporter.cpp
  lib/SubstraitTypes.cpp)

# Meld is built with LLVM's flags, and a library that is linked into the same
# binary and passes MLIR values across the boundary has to agree with it
# about RTTI and exceptions.
llvm_update_compile_flags(MeldSqlFrontend)

target_include_directories(MeldSqlFrontend
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Meld and MLIR are named by the executable and not here, even though this
# is what calls them. LLVM is installed as both a shared library and the
# static archives it was cut from, and whether a symbol comes from one or
# the other is decided by the order the linker reaches them in. A static
# library of its own in front of them changes that order, and a binary that
# ends up with a second copy of LLVM's code generator has two pass
# registries and uses the empty one. So the only thing linked here is
# DuckDB, which is this library's alone, and the MLIR this library calls is
# the MLIR the executable already had.
target_link_libraries(MeldSqlFrontend
  PUBLIC Arrow::arrow_shared
  PRIVATE DuckDB::duckdb)

add_llvm_executable(meld-sql tools/meld-sql.cpp)

llvm_update_compile_flags(meld-sql)

# MeldStore is where the strings a code column stands for come from. One
# application reading another is what the two are: meld-store is the
# storage, and this is a reader of it.
target_link_libraries(meld-sql
  PRIVATE
  MeldSqlFrontend
  MeldStore
  MLIRMeldDialect
  MLIRMeldExecution
  MLIRIR
  MLIRSupport)

# After them, not among them: these archives call into the libraries above
# and nothing calls into them, so they go last and leave LLVM's own order
# alone.
target_link_libraries(meld-sql
  PRIVATE
  MeldBuiltinLowering
  MeldBuiltinExecution
  )

# The JIT resolves the runtime symbols the generated code calls out of this
# process, so its own symbols have to be findable — the same reason meld-run
# does this.
export_executable_symbols(meld-sql)

# A DuckDB that was downloaded rather than installed is not on a path the
# loader searches, so the binary records where it was found.
get_property(MELD_SQL_DUCKDB_RPATH GLOBAL PROPERTY MELD_SQL_DUCKDB_RPATH)
if(MELD_SQL_DUCKDB_RPATH)
  set_property(TARGET meld-sql APPEND PROPERTY
    BUILD_RPATH "${MELD_SQL_DUCKDB_RPATH}")
endif()

add_subdirectory(test)
