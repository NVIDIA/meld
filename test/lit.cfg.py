# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from MLIR's out-of-tree standalone example,
# mlir/examples/standalone/test/lit.cfg.py, which is under this licence:
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-FileCopyrightText: Copyright (c) LLVM Project contributors.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import os

import lit.formats
from lit.llvm import llvm_config

config.name = "Meld"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)
config.suffixes = [".mlir", ".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.meld_obj_root, "test")

llvm_config.use_default_substitutions()

# Keep generated output out of the source tree, and out of test discovery.
# Inputs holds the data files execution tests read, which are not tests.
config.excludes = ["CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py", "Inputs"]

llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)
llvm_config.add_tool_substitutions(["meld-opt", "meld-run"],
                                   [config.meld_tools_dir])
if config.meld_enable_nvptx:
    llvm_config.add_tool_substitutions(["meld-codec"], [config.meld_tools_dir])

# A test that needs a backend this build does not have asks for it with
# REQUIRES, and is reported unsupported rather than failing.
if config.meld_enable_nvptx:
    config.available_features.add("nvptx")
if config.meld_enable_cuda:
    config.available_features.add("cuda")
if config.meld_enable_cudf:
    config.available_features.add("cudf")
