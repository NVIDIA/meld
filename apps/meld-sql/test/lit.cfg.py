# Part of Meld, under the Apache License v2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess

import lit.formats
from lit.llvm import llvm_config

config.name = "meld-sql"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)

# A test is the query it runs. SQL's comment marker is what lit reads its
# directives out of, so the file below the directives is the query, and the
# query is what a reader of the test sees first.
config.suffixes = [".sql"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.meld_sql_obj_root, "test")

llvm_config.use_default_substitutions()

config.excludes = ["CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py", "Inputs"]

llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

# `meld-run` is here so that one test can show the plan this application
# prints is a plan Meld takes, which is the claim the two make about each
# other and the only one worth checking. `meld-store` is here because it
# writes the files holding codes, and a query over one is the only way to
# see that the two agree about what is in them.
llvm_config.add_tool_substitutions(["meld-sql", "meld-run", "meld-store"],
                                   [config.meld_sql_tools_dir])

# The tests read the same files Meld's own execution tests do, which is how
# the two are comparable: the same rows, through a query rather than
# through a plan.
config.substitutions.append(("%inputs", os.path.join(config.meld_src_root, "test", "Execution",
                                                     "Inputs")))

# DuckDB's Substrait extension is downloaded on first use and cached, so a
# machine that has never had the network cannot plan a query and has
# nothing here to run. Asking the binary is the only way to know, and it is
# cheap enough to ask once.
meld_sql = os.path.join(config.meld_sql_tools_dir, "meld-sql")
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
