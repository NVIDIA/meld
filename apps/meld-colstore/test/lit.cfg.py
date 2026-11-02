# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import lit.formats
from lit.llvm import llvm_config

config.name = "meld-colstore"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)

config.suffixes = [".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.meld_colstore_obj_root, "test")

llvm_config.use_default_substitutions()

config.excludes = ["CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py", "Inputs"]

llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

# `meld-run` is the reference: what a store answers is what the same rows
# answer when Meld reads them from the file they came from.
llvm_config.add_tool_substitutions(["meld-colstore", "meld-run"],
                                   [config.meld_colstore_tools_dir])

config.substitutions.append(("%inputs", os.path.join(config.meld_src_root, "test", "Execution",
                                                     "Inputs")))
config.substitutions.append(("%plans", os.path.join(config.meld_src_root, "test", "Execution")))

if config.meld_enable_cuda:
    config.available_features.add("cuda")
