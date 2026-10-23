# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import lit.formats
from lit.llvm import llvm_config

config.name = "meld-velox"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)

config.suffixes = [".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.meld_velox_obj_root, "test")

llvm_config.use_default_substitutions()

config.excludes = ["CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py", "Inputs", "tools"]

llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

llvm_config.add_tool_substitutions(["meld-velox-run"], [config.meld_velox_tools_dir])

config.substitutions.append(("%meld_velox_library", config.meld_velox_library))

# As in Meld's own tests: a run on a target this build does not have is
# reported unsupported rather than failing.
if config.meld_enable_cuda:
    config.available_features.add("cuda")
if config.meld_enable_cudf:
    config.available_features.add("cudf")

# The plans Meld's own execution tests run, and the rows they run them over,
# so that an answer that went through the C interface is comparable with
# the same answer computed directly.
config.substitutions.append(("%execution", os.path.join(config.meld_src_root, "test",
                                                        "Execution")))
