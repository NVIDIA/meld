# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Finds DuckDB, or fetches the release build its own documentation points a C
# embedder at. Defines the imported target DuckDB::duckdb on success.
#
# Only the C API is used, which is the one DuckDB keeps stable across
# versions and across compilers. So a DuckDB that is already installed is
# linked as it is found, with no agreement needed about C++ standard
# libraries, exceptions, or which GCC built it.

set(MELD_SQL_DUCKDB_VERSION "1.5.6" CACHE STRING
  "The DuckDB release to download when one is not already installed")

set(MELD_SQL_DUCKDB_ROOT "" CACHE PATH
  "A directory holding duckdb.h and libduckdb, used in place of a search")

option(MELD_SQL_DOWNLOAD_DUCKDB
  "Download DuckDB's release build when one cannot be found" ON)

# The checksums are of the assets of one release, so they are only meaningful
# together with the version above. A build that asks for a different version
# downloads it without one rather than failing a check against the wrong
# number, and says so.
set(MELD_SQL_DUCKDB_PINNED_VERSION "1.5.6")
set(MELD_SQL_DUCKDB_SHA256_linux-amd64
  "b845005f5132a7d8180057c35e14a7626632258782f871a90861b19c1c03841b")
set(MELD_SQL_DUCKDB_SHA256_linux-arm64
  "b72ed9f05003f5e9d2015f7ceada6416b377d9dd33169cdde3c9e33897856eee")
set(MELD_SQL_DUCKDB_SHA256_osx-universal
  "e0bc007d9b0094c0970ac1847a8601d10aad07cbd2910ce586ec810f77b638d6")

#===-----------------------------------------------------------------------===#
# Which asset this machine wants
#===-----------------------------------------------------------------------===#

function(_meld_sql_duckdb_platform output)
  if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    # One asset serves both of Apple's architectures.
    set(${output} "osx-universal" PARENT_SCOPE)
    return()
  endif()

  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(${output} "" PARENT_SCOPE)
    return()
  endif()

  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    set(${output} "linux-amd64" PARENT_SCOPE)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(${output} "linux-arm64" PARENT_SCOPE)
  else()
    set(${output} "" PARENT_SCOPE)
  endif()
endfunction()

#===-----------------------------------------------------------------------===#
# Fetching
#===-----------------------------------------------------------------------===#

function(_meld_sql_download_duckdb root)
  _meld_sql_duckdb_platform(platform)
  if(NOT platform)
    message(FATAL_ERROR
      "DuckDB publishes no release build for ${CMAKE_SYSTEM_NAME} on "
      "${CMAKE_SYSTEM_PROCESSOR}. Build or install DuckDB and point "
      "MELD_SQL_DUCKDB_ROOT at it, or configure with "
      "-DMELD_BUILD_APPS=OFF.")
  endif()

  set(version ${MELD_SQL_DUCKDB_VERSION})
  set(archive "${CMAKE_CURRENT_BINARY_DIR}/libduckdb-${platform}-${version}.zip")
  set(url "https://github.com/duckdb/duckdb/releases/download/v${version}/libduckdb-${platform}.zip")

  set(expected "")
  if(version STREQUAL MELD_SQL_DUCKDB_PINNED_VERSION)
    set(expected "${MELD_SQL_DUCKDB_SHA256_${platform}}")
  else()
    message(WARNING
      "No checksum is recorded for DuckDB ${version}; it will be downloaded "
      "unverified. The checksums in DuckDB.cmake are for "
      "${MELD_SQL_DUCKDB_PINNED_VERSION}.")
  endif()

  # Already unpacked by an earlier configure, and verified then.
  if(EXISTS "${root}/duckdb.h")
    return()
  endif()

  message(STATUS "Downloading DuckDB ${version} for ${platform}")
  if(expected)
    file(DOWNLOAD "${url}" "${archive}"
      EXPECTED_HASH SHA256=${expected}
      SHOW_PROGRESS STATUS status)
  else()
    file(DOWNLOAD "${url}" "${archive}" SHOW_PROGRESS STATUS status)
  endif()

  list(GET status 0 code)
  if(NOT code EQUAL 0)
    list(GET status 1 reason)
    file(REMOVE "${archive}")
    message(FATAL_ERROR
      "Could not download DuckDB from ${url}: ${reason}. Install DuckDB and "
      "point MELD_SQL_DUCKDB_ROOT at it, or configure with "
      "-DMELD_BUILD_APPS=OFF.")
  endif()

  file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${root}")
  file(REMOVE "${archive}")
endfunction()

#===-----------------------------------------------------------------------===#
# The target
#===-----------------------------------------------------------------------===#

if(NOT TARGET DuckDB::duckdb)
  set(_meld_sql_duckdb_hints "")
  if(MELD_SQL_DUCKDB_ROOT)
    set(_meld_sql_duckdb_hints "${MELD_SQL_DUCKDB_ROOT}")
  endif()

  find_path(MELD_SQL_DUCKDB_INCLUDE_DIR
    NAMES duckdb.h
    HINTS ${_meld_sql_duckdb_hints}
    PATH_SUFFIXES include
    DOC "Path to duckdb.h")
  find_library(MELD_SQL_DUCKDB_LIBRARY
    NAMES duckdb
    HINTS ${_meld_sql_duckdb_hints}
    PATH_SUFFIXES lib lib64
    DOC "Path to the DuckDB library")

  if(NOT MELD_SQL_DUCKDB_INCLUDE_DIR OR NOT MELD_SQL_DUCKDB_LIBRARY)
    if(NOT MELD_SQL_DOWNLOAD_DUCKDB)
      message(FATAL_ERROR
        "DuckDB was not found, and MELD_SQL_DOWNLOAD_DUCKDB is off. Install "
        "DuckDB and point MELD_SQL_DUCKDB_ROOT at it, turn the download on, "
        "or configure with -DMELD_BUILD_APPS=OFF.")
    endif()

    set(_meld_sql_duckdb_root "${CMAKE_CURRENT_BINARY_DIR}/duckdb")
    _meld_sql_download_duckdb("${_meld_sql_duckdb_root}")

    # The release archive is flat: the header and the library sit beside each
    # other, which neither PATH_SUFFIXES default covers.
    set(MELD_SQL_DUCKDB_INCLUDE_DIR "${_meld_sql_duckdb_root}"
      CACHE PATH "Path to duckdb.h" FORCE)
    find_library(MELD_SQL_DUCKDB_LIBRARY
      NAMES duckdb
      HINTS "${_meld_sql_duckdb_root}"
      NO_DEFAULT_PATH
      DOC "Path to the DuckDB library")
    if(NOT MELD_SQL_DUCKDB_LIBRARY)
      message(FATAL_ERROR
        "The DuckDB archive unpacked into ${_meld_sql_duckdb_root} without a "
        "library in it.")
    endif()
  endif()

  message(STATUS "Using DuckDB at ${MELD_SQL_DUCKDB_LIBRARY}")

  add_library(DuckDB::duckdb UNKNOWN IMPORTED)
  set_target_properties(DuckDB::duckdb PROPERTIES
    IMPORTED_LOCATION "${MELD_SQL_DUCKDB_LIBRARY}"
    # SYSTEM, because duckdb.h is not warning-clean under the flags Meld
    # builds with and its diagnostics would otherwise bury the app's own.
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${MELD_SQL_DUCKDB_INCLUDE_DIR}"
    INTERFACE_INCLUDE_DIRECTORIES "${MELD_SQL_DUCKDB_INCLUDE_DIR}")

  # A downloaded DuckDB is somewhere the loader does not look, so where it
  # was found is recorded on the binaries that link it. This is the same
  # treatment the top-level build gives cuDF, and for the same reason.
  get_filename_component(_meld_sql_duckdb_dir "${MELD_SQL_DUCKDB_LIBRARY}" DIRECTORY)
  set_property(GLOBAL PROPERTY MELD_SQL_DUCKDB_RPATH "${_meld_sql_duckdb_dir}")
endif()
