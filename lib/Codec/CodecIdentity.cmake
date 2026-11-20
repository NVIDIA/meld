# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Writes OUT, defining MELD_CODEC_SOURCE_DIGEST as the SHA-256 of INPUTS,
# each prefixed by its length. OUT is rewritten only when it changes.
set(manifest "")
foreach(input IN LISTS INPUTS)
  file(READ "${input}" content)
  string(LENGTH "${content}" length)
  string(APPEND manifest "${length}:${content}")
endforeach()
string(SHA256 digest "${manifest}")
set(text "#define MELD_CODEC_SOURCE_DIGEST \"${digest}\"\n")
if(EXISTS "${OUT}")
  file(READ "${OUT}" previous)
  if(previous STREQUAL text)
    return()
  endif()
endif()
file(WRITE "${OUT}" "${text}")
