# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Turns a PTX file into something a C++ source can hold: a raw string
# literal, included where the string belongs. The PTX has to be inside the
# binary rather than beside it, because it is linked into every plan that
# groups on a GPU and a file that can go missing would make that a
# deployment question rather than a build one.
#
# Run as: cmake -DPTX=... -DLITERAL=... -P EmbedPtx.cmake

file(READ "${PTX}" ptx)
file(WRITE "${LITERAL}" "R\"MELDPTX(\n${ptx})MELDPTX\"\n")
