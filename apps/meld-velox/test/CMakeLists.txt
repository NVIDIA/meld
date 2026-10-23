# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# A suite of its own, with a target of its own: `check-meld` is Meld's, and
# stays passing whether or not this application is built.

set(MELD_VELOX_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(MELD_VELOX_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/..)
set(MELD_VELOX_TOOLS_DIR ${CMAKE_BINARY_DIR}/bin)
set(MELD_VELOX_LIBRARY $<TARGET_FILE:MeldVelox>)

# The host the library is written for is not built here, so what stands in
# for it is: something that loads the library and calls nothing but its C
# interface. It links none of Meld, MLIR or LLVM, because a host does not,
# and a library that only works where they are already loaded would pass
# here and fail there.
#
# It links Arrow's shared library whichever Meld links, as a host links its
# own Arrow whatever the library has inside it.
add_executable(meld-velox-run tools/meld-velox-run.cpp)
set_target_properties(meld-velox-run PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${MELD_VELOX_TOOLS_DIR})
target_include_directories(meld-velox-run
  PRIVATE $<TARGET_PROPERTY:MeldVelox,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(meld-velox-run
  PRIVATE
  Arrow::arrow_shared
  ${CMAKE_DL_LIBS})
add_dependencies(meld-velox-run MeldVelox)

llvm_canonicalize_cmake_booleans(
  MELD_ENABLE_CUDA
  MELD_ENABLE_CUDF)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py.configured
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

# The library's path is a generator expression, which configuring alone
# leaves unexpanded.
file(GENERATE
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  INPUT ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py.configured)

add_lit_testsuite(check-meld-velox "Running the meld-velox tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS MeldVelox meld-velox-run
  )
set_target_properties(check-meld-velox PROPERTIES FOLDER "Tests")
