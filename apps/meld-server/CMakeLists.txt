# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# meld-server: SQL on Meld, over Arrow Flight SQL. The front end is
# meld-sql's — DuckDB plans the query and the Substrait importer turns the
# plan into the meld dialect — and what is here is the protocol in front of
# it.
#
# This is an application and not part of Meld. It links Meld's public
# libraries and includes its public headers; it reaches into neither.

# Flight SQL is a component of Arrow that an installation may not have, and
# it is this application's own dependency. A build that cannot find it
# leaves this program out and says so, rather than failing: `check-meld`
# and the other applications do not need it.
#
# Flight SQL is linked shared, and its Arrow with it, so a build that links
# Arrow's archives leaves this program out too.
if(MELD_ARROW_STATIC)
  message(STATUS "Not building meld-server: Arrow is linked from its archives")
  return()
endif()

find_package(ArrowFlight CONFIG QUIET)
find_package(ArrowFlightSql CONFIG QUIET)

if(NOT ArrowFlight_FOUND OR NOT ArrowFlightSql_FOUND)
  message(STATUS "Not building meld-server: no Arrow Flight SQL "
                 "(install libarrow-flight-sql-dev, or whatever your Arrow calls it)")
  return()
endif()

message(STATUS "Using ArrowFlightSqlConfig.cmake in ${ArrowFlightSql_DIR}")

add_library(MeldServerService STATIC
  lib/FlightSqlService.cpp)

# Meld is built with LLVM's flags, and a library linked into the same binary
# that passes MLIR values across the boundary has to agree with it about
# RTTI and exceptions.
llvm_update_compile_flags(MeldServerService)

target_include_directories(MeldServerService
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Flight SQL is public because the service *is* a FlightSqlServerBase, so
# anything constructing one needs its headers. MeldSqlFrontend is private:
# a caller of this does not plan SQL, it hands over a query.
target_link_libraries(MeldServerService
  PUBLIC
  ArrowFlightSql::arrow_flight_sql_shared
  ArrowFlight::arrow_flight_shared
  Arrow::arrow_shared
  PRIVATE
  MeldSqlFrontend
  MeldStore)

add_llvm_executable(meld-server tools/meld-server.cpp)

llvm_update_compile_flags(meld-server)

target_link_libraries(meld-server
  PRIVATE
  MeldServerService
  MLIRMeldDialect
  MLIRMeldExecution
  MLIRIR
  MLIRSupport)

# After them, not among them: these archives call into the libraries above
# and nothing calls into them, so they go last and leave LLVM's own order
# alone.
target_link_libraries(meld-server
  PRIVATE
  MeldBuiltinLowering
  MeldBuiltinExecution
  )

# The JIT resolves the runtime symbols the generated code calls out of this
# process, so its own symbols have to be findable — the same reason
# meld-run and meld-sql do this.
export_executable_symbols(meld-server)

# DuckDB arrives through MeldSqlFrontend, and one that was downloaded rather
# than installed is not on a path the loader searches, so the binary records
# where it was found.
get_property(MELD_SQL_DUCKDB_RPATH GLOBAL PROPERTY MELD_SQL_DUCKDB_RPATH)
if(MELD_SQL_DUCKDB_RPATH)
  set_property(TARGET meld-server APPEND PROPERTY
    BUILD_RPATH "${MELD_SQL_DUCKDB_RPATH}")
endif()

add_subdirectory(test)
