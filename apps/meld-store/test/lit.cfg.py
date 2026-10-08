# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import lit.formats
from lit.llvm import llvm_config

config.name = "meld-store"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)

# A test here is a handful of commands and what they should print, so there
# is nothing underneath the directives for the suffix to name.
config.suffixes = [".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.meld_store_obj_root, "test")

llvm_config.use_default_substitutions()

config.excludes = ["CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py", "Inputs"]

llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

# `meld-run` is here so that one test can show the file this application
# writes is a file Meld reads, which is the whole of what the two have to
# agree about.
llvm_config.add_tool_substitutions(["meld-store", "meld-run"], [config.meld_store_tools_dir])

# The table encoded here is the one Meld's own execution tests read, so the
# two hold the same rows.
config.substitutions.append(("%inputs", os.path.join(config.meld_src_root, "test", "Execution",
                                                     "Inputs")))
