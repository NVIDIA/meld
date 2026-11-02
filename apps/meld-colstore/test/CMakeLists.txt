# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# A suite of its own, with a target of its own: `check-meld` is Meld's, and
# stays passing whether or not this application is built.

set(MELD_COLSTORE_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(MELD_COLSTORE_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/..)

# An application's binary goes beside the ones it is built next to.
set(MELD_COLSTORE_TOOLS_DIR ${CMAKE_BINARY_DIR}/bin)

# 1 or 0, which is what the Python reading it understands.
llvm_canonicalize_cmake_booleans(MELD_ENABLE_CUDA)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

add_lit_testsuite(check-meld-colstore "Running the meld-colstore tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS meld-colstore meld-run
  )
set_target_properties(check-meld-colstore PROPERTIES FOLDER "Tests")
