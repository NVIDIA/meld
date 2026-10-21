# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import lit.formats
from lit.llvm import llvm_config

config.name = "meld-group-range"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)

# The plans are under Inputs, so that what a test file holds is the
# commands and what they should print.
config.suffixes = [".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.meld_group_range_obj_root, "test")

llvm_config.use_default_substitutions()

config.excludes = ["CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py", "Inputs", "tools"]

llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

llvm_config.add_tool_substitutions(["meld-group-range-run"], [config.meld_group_range_tools_dir])

# The runs on a card are skipped where this build cannot reach one.
if config.meld_enable_cuda:
    config.available_features.add("cuda")
