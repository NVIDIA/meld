# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# A suite of its own, with a target of its own: `check-meld` is Meld's, and
# stays passing whether or not this application is built.

set(MELD_SQL_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(MELD_SQL_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/..)

# Where `meld-sql` is, which is also where `meld-run` is: an application's
# binary goes beside the ones it is built next to.
set(MELD_SQL_TOOLS_DIR ${CMAKE_BINARY_DIR}/bin)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

add_lit_testsuite(check-meld-sql "Running the meld-sql tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS meld-sql meld-run meld-store
  )
set_target_properties(check-meld-sql PROPERTIES FOLDER "Tests")
