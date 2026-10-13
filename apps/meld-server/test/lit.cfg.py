# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess

import lit.formats
from lit.llvm import llvm_config

config.name = "meld-server"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)

config.suffixes = [".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.meld_server_obj_root, "test")

llvm_config.use_default_substitutions()

config.excludes = ["CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py", "tools"]

llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

llvm_config.add_tool_substitutions(["meld-server", "meld-flight-roundtrip"],
                                   [config.meld_server_tools_dir])

# The same rows Meld's own execution tests read, so that an answer served
# over a socket is comparable with the same answer computed directly.
config.substitutions.append(("%inputs", os.path.join(config.meld_src_root, "test", "Execution",
                                                     "Inputs")))

# DuckDB's Substrait extension is downloaded on first use and cached, so a
# machine that has never had the network cannot plan a query and has
# nothing here to run. meld-sql's `--check-planner` is what answers that,
# and this suite needs the same thing it does.
meld_sql = os.path.join(config.meld_server_tools_dir, "meld-sql")
try:
    planner = subprocess.run([meld_sql, "--check-planner"], capture_output=True, timeout=120)
    if planner.returncode == 0:
        config.available_features.add("duckdb-substrait")
    else:
        lit_config.note("no SQL planner: " + planner.stderr.decode(errors="replace").strip())
except OSError as reason:
    lit_config.note("no SQL planner: %s" % reason)
except subprocess.TimeoutExpired:
    lit_config.note("no SQL planner: it did not start within two minutes")
