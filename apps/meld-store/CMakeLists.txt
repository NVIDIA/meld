# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# meld-store: the strings a dictionary-encoded column's codes stand for.
# Meld reads the codes and asks this for the strings, through the interface
# in meld/Execution/Dictionary.h.
#
# This is an application and not part of Meld. It links Meld's public
# libraries and includes its public headers; it reaches into neither.

add_library(MeldStore STATIC
  lib/DictionaryEncode.cpp
  lib/FixtureDictionary.cpp)

# Meld is built with LLVM's flags, and a library linked into the same binary
# has to agree with it about RTTI and exceptions.
llvm_update_compile_flags(MeldStore)

target_include_directories(MeldStore
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Only Arrow, for the same reason meld-sql names only DuckDB: a static
# library in front of LLVM changes the order the linker reaches its symbols
# in, and the binary can end up with a second copy of them. What LLVM this
# uses is the LLVM the executable already had.
target_link_libraries(MeldStore
  PUBLIC Arrow::arrow_shared)

set(LLVM_LINK_COMPONENTS Support)

add_llvm_executable(meld-store tools/meld-store.cpp)

llvm_update_compile_flags(meld-store)

target_link_libraries(meld-store
  PRIVATE
  MeldStore)

add_subdirectory(test)
